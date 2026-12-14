"""Render the navigation format/reconstruction report alongside its real outputs."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/radelft_scene6_v4/odometry_6dof_candidate'


def main():
    a=json.loads((OUT/'analysis.json').read_text(encoding='utf-8'))
    prose='''# Scene6 原始导航格式与6DoF恢复

官方 gps_odom 是二维化的输出，但原始 GPS/IMU 并没有丢失全部垂直信息。本次生成了 **an_device 导航参考点的6DoF候选位姿**，未改动标定或现有3D标注，也未将它冒充为已校准的LiDAR位姿。

## 文件与字段

实际数据在 `Scene6/rosDS/*.topic.json`，结构为 `{"topic_info":{"name":...,"msg_type":...},"messages":[...]}`。它们是ROS1消息的JSON导出，不是原始bag或已经排列好的轨迹CSV。每条消息另有 `_timestamp_ns`，部分数值可能以字符串序列化，需显式转数值；保留原始文件。

| Topic文件 | ROS消息类型 | 实际内容与单位 |
|---|---|---|
| gps_odom | nav_msgs/Odometry | 27936条，约100Hz。header=utm、child=an_device；pose.position x/y为米，z全部为0；四元数xyzw只保留yaw，roll/pitch为0。twist线速度m/s、角速度rad/s；pose/twist协方差各36个元素，行优先6×6。 |
| gps_fix | sensor_msgs/NavSatFix | 27940条，约100Hz。frame=an_device，latitude/longitude为度，altitude为米且随时间变化；position_covariance是ENU方向的3×3、单位m²；另有status/service和协方差类型。 |
| gps_vel | geometry_msgs/TwistWithCovarianceStamped | 27940条，约100Hz。frame=enu，linear x/y/z分别为东/北/上速度，m/s；36元素协方差。存在真实的非零垂直速度。 |
| imu_data | sensor_msgs/Imu | 27848条，约100Hz。frame=an_device；orientation为xyzw四元数，angular_velocity xyz为rad/s，linear_acceleration xyz为m/s²。orientation/gyro/acc各有9元素协方差；gyro/acc的全零协方差表示未知，不能当成零误差。加速度样例z接近9.8，包含重力效应，不可直接二次积分。 |
| gps_gga | std_msgs/String | 27940条，约100Hz。NMEA GPGGA文本；该场景quality始终1、卫星数4、HDOP=1.5、geoid separation=0，不能用这些固定字段推断真实RTK精度，也不能视为独立定位源。 |
| gps_pos_type / gps_nav_status | std_msgs/String | 约100Hz。前者有RTK_INTEGER、NONE、DIFF_PSEUDORANGE；后者始终READY。判断定位质量应保留pos_type，READY不能替代RTK状态。 |
| gps_time_ref | sensor_msgs/TimeReference | 2794条，约10Hz。独立time_ref与ROS header的时间域相差约18.001秒，不能直接把18秒加到所有传感器时间上。 |
| tf | tf2_msgs/TFMessage的转换结果 | 导出器尝试查询base_link到目标frame的4×4矩阵；an_device/rslidar条目为空，现有非空odom/map变换也为平面形式，不能从中补出完整传感器安装外参。 |

时间读取为 `int(secs)*1_000_000_000 + int(nsecs)` 或 `int(_timestamp_ns)`，不要先转浮点纳秒。协方差行优先；ROS四元数为xyzw，不能与wxyz格式混用。Odometry pose以header.frame_id为参考，twist以child_frame_id为参考。

## 本次实际恢复

1. 将经纬度及提供的高度按WGS84公式转ECEF，再转以首个GPS fix为原点的**固定局部ENU**。保留East/North/Up，未把Up设成零。
2. 按时间插值GPS位置，使用IMU完整四元数作SLERP；各位置处的局部ENU姿态运送到同一个固定ENU参考系。
3. 输出 `T_enu_from_an_device`。此矩阵将an_device坐标中的点变换到局部世界坐标；不是逆变换，也不是LiDAR坐标的世界位姿。
4. 按全部2793个LiDAR时间戳采样，2785帧有完整覆盖。最前8帧没有IMU姿态，明确标为invalid，矩阵填NaN并给出valid掩码，不外推、不填平面姿态。另保留100Hz左右的IMU采样率输出。
5. 保留定位质量与复核标记，并附原始位置/姿态的报告协方差。没有编造位置和姿态的交叉协方差或宣称这些输入彼此独立。

发现一个直接拼接会出错的地方：**odom的UTM网格yaw与IMU的ENU yaw相差约1.083°**；差值与UTM31区的子午线收敛角一致。不能拿UTM的XY坐标直接配未经世界轴转换的IMU四元数。本输出统一使用固定ENU。

提供的高度字段全程变化约2.053米，IMU roll范围约−0.944°到8.268°，pitch约−0.967°到4.321°。这些包括安装角、导航滤波修正、噪声与真实运动，不能全部解释为道路坡度。IMU开头存在明显姿态收敛过程，应复核。

GPS高度的一秒差分与GPS Up速度的差，中位数约0.0152m/s、P95约0.0700m/s；说明两个垂直字段具有内部一致性，但可能出自同一导航解，不能当作独立精度验证。图中橙色区域为定位降级时段。

NavSatFix消息规范定义椭球高，但本数据的实际高度基准没有独立确认，GGA里的geoid字段恒为零。当前仅输出以首帧为基准的研究候选，绝对高程不能直接宣称准确。GPS天线和IMU虽使用相同frame_id，设备是否已做杆臂补偿也没有文档证明。

## 离可用于LiDAR标注的6DoF还差什么

需要 `T_an_device_from_lidar`，才能构成 `T_enu_from_lidar(t) = T_enu_from_an_device(t) @ T_an_device_from_lidar`。本次尝试了完整手眼拟合：使用之前重新配准的补偿LiDAR扫描对，24组训练、22组留出。留出3D平移差P95约0.186m、完整旋转差P95约1.370°；线性近似下垂直杆臂标准差约0.93m、roll约3.30°，且该误差估计还忽略相关噪声。因此没有接受或部署这组外参，也没有生成伪装为最终结果的LiDAR世界轨迹。

下一步应以LiDAR扫描到局部地图的完整6DoF约束保持局部连续性，以IMU姿态/角速度约束姿态，用带质量权重的GNSS三维位置限制全局漂移，并同时估计或独立测量传感器安装外参、时间偏移和惯性偏置。优化保留XYZ与roll/pitch/yaw，定位退化段和开头姿态收敛段降低权重；在留出路段检查静态点云重合与轨迹误差后，再接入track ID的世界坐标计算。

当前的设备位姿可以作为这个优化的初始化；既有camera–LiDAR v4投影、逐点补偿和12878个候选框未被本次导航研究改写。

## 输出

- `T_enu_from_an_device_at_lidar.npz`：int64时间戳、N×4×4矩阵、valid/review掩码、定位类型、ENU位置协方差、原始姿态报告协方差及地理原点。
- `navigation_6dof_at_lidar.csv`：2793行，时间、位置、xyzw、RPY和质量标记；无姿态覆盖的字段留空。
- `navigation_6dof_valid_only.tum`：2785个有效样本，timestamp tx ty tz qx qy qz qw。
- `navigation_6dof_imu_rate.npz`：约100Hz设备位姿候选。
- `analysis.json`：字段样例、数值统计、手眼拟合与限制。

官方消息定义：[Odometry](https://github.com/ros/common_msgs/blob/noetic-devel/nav_msgs/msg/Odometry.msg)、[NavSatFix](https://github.com/ros/common_msgs/blob/noetic-devel/sensor_msgs/msg/NavSatFix.msg)、[Imu](https://github.com/ros/common_msgs/blob/noetic-devel/sensor_msgs/msg/Imu.msg)。
'''
    (OUT/'README.zh-CN.md').write_text(prose,encoding='utf-8')
    row=''.join(f'<tr><td>{k}</td><td>{v["msg_type"]}</td><td>{v["samples"]}</td></tr>' for k,v in a['format'].items())
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Scene6 GPS/IMU 6DoF</title><style>body{{max-width:1300px;margin:auto;padding:26px;background:#0b1420;color:#dce8f4;font:16px/1.8 system-ui,"Microsoft YaHei"}}a{{color:#80dbee}}img{{width:100%}}.card{{background:#172539;padding:20px;margin:20px 0;border-radius:12px}}table{{width:100%;border-collapse:collapse}}td,th{{padding:8px;border-bottom:1px solid #354b64;text-align:left}}pre{{white-space:pre-wrap}}</style>
<h1>有高度与完整姿态，不能用平面odom替代6DoF</h1><div class="card"><p>已恢复<b>导航设备an_device</b>的6DoF候选，按2793个LiDAR时刻采样，<b>2785帧有效</b>，前8帧缺少IMU覆盖。未将候选外参部署到LiDAR，也没有改写3D标注。</p><p>高度字段变化约<b>{a['relative_altitude_change_m']:.3f}米</b>；IMU完整RPY明显变化。固定ENU矩阵保留Up与三轴姿态，未假定平路。</p></div>
<img src="height_attitude_validation.png"><p>橙色阴影是GNSS定位退化；开头IMU姿态存在收敛过程。高度和姿态变化还含导航误差与安装角，不等同于真实道路坡度。</p>
<h2>原始JSON消息</h2><table><tr><th>Topic</th><th>ROS类型</th><th>样本数</th></tr>{row}</table>
<div class="card"><h2>不能直接拼接的坐标系</h2><p>odom使用UTM网格，IMU姿态与ENU一致；两者yaw差约1.083°，与子午线收敛角相符。本输出使用统一的固定局部ENU。NavSatFix规范中的椭球高与数据实际高程基准仍需核验。</p><pre>T_enu_from_lidar(t) = T_enu_from_an_device(t) @ T_an_device_from_lidar</pre><p>后一个静态外参尚未验证。完整手眼拟合的22组留出平移差P95约0.186m、旋转差P95约1.370°，垂直杆臂线性标准差约0.93m，故未接受。下一步需LiDAR地图约束、IMU与带定位质量权重的GNSS联合优化，而不是将GPS高度简单填入原平面odom。</p></div>
<p><a href="README.zh-CN.md">完整中文格式、恢复方法与限制</a> · <a href="navigation_6dof_at_lidar.csv">2793帧CSV</a> · <a href="T_enu_from_an_device_at_lidar.npz">矩阵/质量/协方差NPZ</a> · <a href="navigation_6dof_valid_only.tum">有效设备轨迹TUM</a> · <a href="navigation_6dof_imu_rate.npz">约100Hz候选</a> · <a href="analysis.json">样例与诊断参数</a></p></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8')
    print('Built navigation format and 6DoF candidate report')


if __name__=='__main__':main()
