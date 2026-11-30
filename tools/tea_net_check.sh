#!/usr/bin/env bash
# YDLIDAR TEA 연결 점검 (젯슨/Orin 에서). TEA 는 이더넷(TCP)으로 붙는다.
#   bash tools/tea_net_check.sh                 # 기본 IP 192.168.0.11, 포트 8090
#   bash tools/tea_net_check.sh 192.168.0.11 8090
#
# 근거: TEA 사용자 매뉴얼 1.2절 (기본 IP 192.168.0.11 / 255.255.255.0, PC 를 같은 대역에),
#       2.6절 TEA.launch (port=192.168.0.11, baudrate=8090 = TCP 포트, device_type 1 = TCP), 전원 12 V.
# 순서: 전원 → 링크 → 같은 대역 IP → ping → TCP 포트 → ROS 토픽. 앞에서 막히면 뒤는 볼 필요가 없다.

LIDAR_IP=${1:-192.168.0.11}
PORT=${2:-8090}
SUBNET=${LIDAR_IP%.*}          # 192.168.0
ok()   { echo "  ✅ $*"; }
ng()   { echo "  ❌ $*"; FAIL=1; }
info() { echo "  ·  $*"; }
FAIL=0

echo "[1] 이더넷 링크와 IP"
IFACES=$(ip -o link show | awk -F': ' '{print $2}' | grep -E '^(eth|en)' | cut -d@ -f1)
if [ -z "$IFACES" ]; then ng "유선 인터페이스가 없다 (ip link)"; fi
HAVE_IP=""
for i in $IFACES; do
  STATE=$(cat /sys/class/net/$i/operstate 2>/dev/null)
  ADDR=$(ip -4 -o addr show dev "$i" | awk '{print $4}')
  info "$i: 링크 $STATE, IP ${ADDR:-없음}"
  if [[ "$ADDR" == $SUBNET.* ]]; then HAVE_IP=$i; fi
done
if [ -n "$HAVE_IP" ]; then
  ok "$HAVE_IP 이 $SUBNET.x 대역에 있다"
  if ip -4 -o addr show dev "$HAVE_IP" | grep -q "$LIDAR_IP/"; then ng "젯슨 IP 가 라이다와 같다 ($LIDAR_IP). 다른 번호로 바꾼다"; fi
else
  ng "$SUBNET.x 대역 IP 가 없다. 예) 연결 이름 확인 후 고정 IP 설정:"
  echo "       nmcli con show"
  echo "       sudo nmcli con mod \"<유선 연결 이름>\" ipv4.method manual ipv4.addresses $SUBNET.100/24"
  echo "       sudo nmcli con up \"<유선 연결 이름>\""
  echo "     링크가 down 이면: 케이블(RJ45), TEA 전원 12 V(어댑터/배터리 분배), TEA 가 도는 소리부터 본다"
fi

echo "[2] ping $LIDAR_IP"
if ping -c 3 -W 1 "$LIDAR_IP" > /dev/null 2>&1; then
  ok "응답한다"
else
  ng "응답 없음. 전원·케이블·IP 대역을 본다. TEA 의 IP 를 바꿨다면 EaiLidarTest(Windows) 네트워크 설정에서 확인"
fi

echo "[3] ROS 토픽"
if ! command -v ros2 > /dev/null; then
  info "ros2 가 없다: source /opt/ros/humble/setup.bash && source install/setup.bash"
else
  info "ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-(없음)} (팀 설정 2)"
  [ "${ROS_DOMAIN_ID}" = "2" ] || ng "ROS_DOMAIN_ID 가 2 가 아니다: export ROS_DOMAIN_ID=2"
  if timeout 5 ros2 topic list 2>/dev/null | grep -qx /scan; then
    HZ=$(timeout 6 ros2 topic hz /scan 2>/dev/null | awk '/average rate/{print $3; exit}')
    if [ -n "$HZ" ]; then ok "/scan ${HZ} Hz (tea.yaml frequency 20)"; else ng "/scan 은 있는데 메시지가 안 온다 (드라이버 로그 확인)"; fi
    info "TCP 포트 검사는 건너뛴다: 드라이버가 이미 붙어 있다"
  else
    info "/scan 이 아직 없다. 드라이버를 켜기 전이면 정상"
    echo "[4] TCP 포트 $PORT (드라이버를 켜기 전에만 본다)"
    if timeout 2 bash -c "</dev/tcp/$LIDAR_IP/$PORT" 2>/dev/null; then
      ok "열려 있다. 이제 드라이버를 켠다 (팀 bringup 의 TEA 드라이버, 설정 src/bringup/config/tea.yaml)"
    else
      ng "연결 안 됨. ping 은 되는데 여기서 막히면 포트(tea.yaml baudrate) 를 확인한다"
    fi
  fi
fi

echo
if [ $FAIL = 0 ]; then echo "연결 정상 → python3 tools/tea_check.py spec"; else echo "❌ 위의 첫 번째 실패부터 고친다"; fi
exit $FAIL
