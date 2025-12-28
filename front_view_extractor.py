#!/usr/bin/env python3
"""
ROS2トピック /vectornav/pose から姿勢情報を取得し、
現在位置の前方視野を切り出して64x64にリサイズして表示するスクリプト
"""

import cv2
import numpy as np
import argparse
import sys
import threading
from scipy.spatial.transform import Rotation

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseWithCovarianceStamped


def ecef_to_pixel(x_ecef, y_ecef):
    """
    ECEF座標をpixel座標に変換

    変換式:
        x_pixel = 1839323.0 - 3.39704 * x_ecef - 4.60004 * y_ecef
        y_pixel = -50240009.0 - 7.74396 * x_ecef + 5.92272 * y_ecef

    Args:
        x_ecef: ECEF x座標 [m]
        y_ecef: ECEF y座標 [m]

    Returns:
        tuple: (x_pixel, y_pixel) pixel座標
    """
    x_pixel = 1839323.0 - 3.39704 * x_ecef - 4.60004 * y_ecef
    y_pixel = -50240009.0 - 7.74396 * x_ecef + 5.92272 * y_ecef

    return int(x_pixel), int(y_pixel)


class FrontViewExtractor(Node):
    """前方視野を切り出すROS2ノード"""

    def __init__(self, image_path):
        super().__init__('front_view_extractor')

        # 画像を読み込む
        self.original_image = cv2.imread(image_path)
        if self.original_image is None:
            self.get_logger().error(f"画像ファイル '{image_path}' を読み込めませんでした")
            sys.exit(1)

        self.get_logger().info(f"画像サイズ: {self.original_image.shape[1]}x{self.original_image.shape[0]}")

        # スケーリング: 1 pixel = 0.1739579 m
        self.meters_per_pixel = 0.1739579

        # 切り出し範囲（メートル）
        self.front_range_m = 12.8  # 前方12.8m
        self.side_range_m = 6.4    # 左右6.4m（合計12.8m幅）

        # 切り出し範囲（ピクセル）
        self.front_range_px = int(self.front_range_m / self.meters_per_pixel)
        self.side_range_px = int(self.side_range_m / self.meters_per_pixel)

        self.get_logger().info(f"切り出し範囲: 前方{self.front_range_px}px, 左右{self.side_range_px}px")

        # 出力サイズ
        self.output_size = (64, 64)

        # 現在位置と向き
        self.current_position = None  # (x_ecef, y_ecef, z_ecef, yaw)
        self.lock = threading.Lock()

        # サブスクライバー
        self.subscription = self.create_subscription(
            PoseWithCovarianceStamped,
            '/vectornav/pose',
            self.pose_callback,
            10
        )

        self.get_logger().info("ROS2トピック /vectornav/pose をサブスクライブしています...")

    def pose_callback(self, msg):
        """ROS2トピックからのコールバック"""
        with self.lock:
            # ECEF座標を取得
            x_ecef = msg.pose.pose.position.x
            y_ecef = msg.pose.pose.position.y
            z_ecef = msg.pose.pose.position.z

            # クォータニオンからyaw角を抽出
            q = msg.pose.pose.orientation
            rotation = Rotation.from_quat([q.x, q.y, q.z, q.w])
            euler = rotation.as_euler('xyz', degrees=True)
            yaw_imu = euler[2]  # z軸周りの回転（度）

            self.current_position = (x_ecef, y_ecef, z_ecef, yaw_imu)

    def extract_front_view(self):
        """現在位置の前方視野を切り出して64x64にリサイズ（最適化版）"""
        with self.lock:
            if self.current_position is None:
                return None

            x_ecef, y_ecef, z_ecef, yaw_imu = self.current_position

        # ECEF座標をpixel座標に変換
        x_pixel, y_pixel = ecef_to_pixel(x_ecef, y_ecef)

        # 画像サイズを取得
        height, width = self.original_image.shape[:2]

        # 回転角度を計算
        # IMU: yaw=0が画像y軸負の方向（上）、反時計回りが正
        # 車両の向きを画像上方向に合わせるため、逆方向に回転
        rotation_angle = -yaw_imu

        # 出力画像のサイズ（切り出し範囲）
        crop_width = self.side_range_px * 2  # 左右合計
        crop_height = self.front_range_px     # 前方

        # 回転行列を作成（現在位置を中心に回転）
        rotation_matrix = cv2.getRotationMatrix2D((x_pixel, y_pixel), rotation_angle, 1.0)

        # アフィン変換行列を調整して、切り出しと回転を同時に実行
        # 出力画像の中心を計算（現在位置が中央底面になるように）
        # x方向：中央、y方向：底面（最大値）
        output_center_x = crop_width / 2
        output_center_y = crop_height  # 底面なので高さの最大値

        # 平行移動成分を調整
        # 参考: https://qiita.com/ackermanrf128/items/0ff0b57978cadb38a3ce
        rotation_matrix[0][2] += -x_pixel + output_center_x
        rotation_matrix[1][2] += -y_pixel + output_center_y

        # 回転と切り出しを同時に実行
        cropped = cv2.warpAffine(
            self.original_image,
            rotation_matrix,
            (crop_width, crop_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )

        # 64x64にリサイズ
        resized = cv2.resize(cropped, self.output_size, interpolation=cv2.INTER_LINEAR)

        return resized

    def get_display_image(self):
        """表示用の画像を生成"""
        front_view = self.extract_front_view()

        if front_view is None:
            # データがない場合は黒い画像を表示
            front_view = np.zeros((self.output_size[1], self.output_size[0], 3), dtype=np.uint8)
            cv2.putText(front_view, "Waiting...", (5, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

        return front_view


def main():
    parser = argparse.ArgumentParser(
        description='現在位置の前方視野を切り出して64x64で表示'
    )
    parser.add_argument('image', help='画像ファイルのパス')

    args = parser.parse_args()

    # ROS2初期化
    rclpy.init()

    # ノードを作成
    node = FrontViewExtractor(args.image)

    # ROS2をスレッドで実行
    ros_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    ros_thread.start()

    node.get_logger().info("表示を開始しました。Ctrl+C または 'Q' キーで終了します。")

    # 表示用のウィンドウ
    window_name = 'Front View (64x64)'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        # メインループ（画像を更新して表示）
        while rclpy.ok():
            # 画像を取得して表示
            image = node.get_display_image()
            cv2.imshow(window_name, image)

            # キー入力をチェック（30Hzで更新）
            key = cv2.waitKey(33) & 0xFF
            if key == ord('q') or key == 27:  # 'q' or ESC
                break
    except KeyboardInterrupt:
        pass
    finally:
        # クリーンアップ
        node.get_logger().info("終了しています...")
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
