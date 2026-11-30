# LiDAR 확인과 base_link 기준 장착 값

배정 업무: "라이다 나오는 것 확인, base link 기준으로 차량 파라미터 수정 (라이다 중심점 대비 차량 스펙 반영)"

## 1. 좌표 약속 (팀 `mount.yaml`)

- **base_link = 후륜축 중심을 지면에 내린 점.** x 앞, y 왼쪽, z 위 (REP-103).
- 센서 위치 = `plate`(실측) + `*_on_plate`(도면). launch가 static TF `base_link → laser` 를 만든다.
- `/scan_filtered` 의 frame_id 는 `laser`. 각도 0 = 정면, 반시계 +.

```
          y (왼쪽)
          ▲
  ┌───────┼───────────────┐
  │  ●────┼──────── ◎ ────┼──► x (앞)       ● base_link (후륜축 중심, 지면)
  │       │   0.27 m  TEA │                  ◎ LiDAR (TEA 중심, z ≈ 0.154 m)
  └───────┼───────────────┘
        후륜축            앞범퍼 (LiDAR 에서 약 0.1 m, 실측)
```

## 2. 지금 값

| 값 | 팀 레포 위치 | 지금 | 상태 |
|---|---|---|---|
| 후륜축 → 판 원점 `plate.x` | `mount.yaml` | 0.20 | ❗ 임시값. **실측** |
| 판 원점 → TEA 중심 `laser_on_plate.x` | `mount.yaml` | 0.070 | 도면 |
| **후륜축 → LiDAR x** | (계산) | **0.27** | plate.x 실측 후 확정 |
| 지면 → 판 아랫면 `plate.z` | `mount.yaml` | 0.094 | 11/26 실측 반영 |
| 판 → 레이저 평면 `laser_on_plate.z` | `mount.yaml` | 0.0596 | 좌석 3.2 mm + 데이터시트 56.4 mm |
| **레이저 높이** | (계산) | **≈ 0.154** | 파이프 높이보다 낮아야 파이프가 보인다 |
| 축간 거리 `wheelbase` | `vesc.yaml`, `lane_follow` | 0.25 | ❗ 임시값 (RoboRacer 표준 ≈ 0.33). **실측** |
| LiDAR → 앞범퍼 `ttc_margin` | `safe.yaml` | 0.1 | 범퍼까지 실측 |

## 3. LiDAR 위치가 들어가는 곳

| 어디 | 왜 |
|---|---|
| `mount.yaml` `plate.x` | TF. RViz에서 스캔이 차 모양과 맞는 자리에 찍힌다 |
| `mode_manager` `ttc_margin` | AEB 거리 = LiDAR 거리 − 범퍼까지 거리 |
| `mode_manager` `alongside_x_behind` | 차 뒤끝은 LiDAR 보다 (0.27 + 후륜축→뒤범퍼) 뒤에 있다. 박스 옆을 지날 때 이 범위까지 "옆에 있음"으로 본다 |
| gap `half_width` | LiDAR가 앞에 있으면 코너에서 앞이 먼저 꺾여 뒤가 안쪽 모서리를 긁는다 → 0.35 (README 지연 실험) |
| gap `lidar_x` (pursuit 모드) | 목표점을 base_link 로 옮겨 조향 계산 |
| 시뮬 `--lidar-x`, f1sim_ms `scan_distance_to_base_link` | 시뮬과 실차를 같게 |

## 4. 실차 확인 순서 (도구: `tools/tea_net_check.sh`, `tools/tea_check.py`)

근거는 YDLIDAR TEA 사용자 매뉴얼(EAI, 2023)이다. TEA 는 USB가 아니라 **이더넷(TCP)** 으로 붙는다.

| 항목 | 값 (매뉴얼 / 팀 `tea.yaml`) |
|---|---|
| 전원 | 12 V (매뉴얼은 12 V 1 A 어댑터, 데이터시트 9~28 V) |
| IP / 마스크 | 192.168.0.11 / 255.255.255.0. 젯슨은 192.168.0.x (11 아님) 고정 IP |
| TCP 포트 | 8090 (`baudrate` 자리에 쓴다) |
| 종류 | `lidar_type` 0 (TOF), `device_type` 1 (TCP) |
| 주기 | 20 Hz → 빔 간격 0.24°, 300° 안 약 1250점 |
| 좌표 | 0° 정면, +90° 왼쪽, -90° 오른쪽 (REP-103 과 같다). 케이블 쪽 60° 가 사각 |

**0. 젯슨 없이 미리 (Windows 노트북):** TEA 를 노트북 랜 포트에 꽂고 12 V 를 준 뒤, 노트북 IP 를 192.168.0.100/24 로 바꾸고
EaiLidarTest (ydlidar.com 다운로드) 로 점이 나오는지 본다. 방화벽에서 EaiLidarTest 를 허용해야 한다 (매뉴얼 1.2절).

**1. 연결** (드라이버를 켜기 전)

```bash
bash tools/tea_net_check.sh            # 링크 → IP 대역 → ping → TCP 8090 → ROS 토픽 순서로 본다
```

**2. 드라이버를 켠 뒤 사양 확인**

```bash
export ROS_DOMAIN_ID=2
source ~/2026AUTOLAB_team2/install/setup.bash
python3 tools/tea_check.py live                           # 1초마다 Hz, 빔 수, 유효 각도, 앞/왼/오 거리
python3 tools/tea_check.py spec --expect-frame laser_frame   # 주기 20 Hz, 분해능 0.24°, ±150°, 유효 비율
ros2 run tf2_ros tf2_echo base_link laser                 # x ≈ 0.27, z ≈ 0.154
```

- 유효 각도가 한쪽만 짧으면 팀 `tea.yaml` 의 `sample_rate` 를 25 로 (fixed_resolution 이 스캔 끝을 자른다).

**3. 방향** (가장 중요): 차 **왼쪽 앞 45°, 약 1 m** 에 박스 하나, 주변 1.5 m 는 비운다.

```bash
python3 tools/tea_check.py orient --expect 45 --topic /scan_filtered
```

- `좌우가 뒤집힘` → `scan_filter.flip`, `각도가 어긋남` → `scan_filter.yaw_offset_deg` 를 제안값으로 고친다.
- 오른쪽(`--expect -45`)과 정면(`--expect 0`)도 한 번씩 본다.

**4. 거리**: 정면에 박스, TEA 중심(원통 축)에서 박스 면까지 줄자로 잰다.

```bash
python3 tools/tea_check.py dist --expect-dist 1.00 --topic /scan_filtered   # 오차 ±3 cm 안
```

RViz(Fixed Frame `base_link`)에서는 같은 박스가 약 1.27 m 에 찍힌다 (후륜축 → TEA 0.27 m).

**5. 정지 잡음과 원본 저장**: 차를 세우고 시야에서 사람이 빠진다.

```bash
python3 tools/tea_check.py all --expect 45 --save tea_$(date +%m%d).npz --topic /scan_filtered
python3 tools/tea_check.py all --expect 45 --npz tea_1203.npz      # 나중에 노트북에서 ROS 없이 다시 판정
```

**6. 시야와 줄자 실측**
- ±150° 안에 차체(카메라 타워, 케이블)가 찍히지 않는지 `live` 의 유효 비율과 RViz 로 본다.
- 줄자: 후륜축 중심 → TEA 중심(x), TEA 중심 → 앞범퍼, 후륜축 → 앞바퀴축(= wheelbase), 후륜축 → 뒤범퍼.
- 값을 팀 레포 `mount.yaml`, `vesc.yaml`, `safe.yaml` 과 이 레포 `config/pursuit.yaml` 에 넣고, 시뮬은 `--lidar-x <실측값>` 으로 다시 돌린다.
