## activate venv
source .venv/bin/activate

## auto collect data
python scripts/auto_collect.py --output data/auto_collected

## train
yolo train model=yolo26n.pt data="data/Fruit Game.yolo26/data.yaml" epochs=100 imgsz=640
## finetune
python scripts/split_and_train.py --finetune

## train with spliting data
python scripts/split_and_train.py

## copy train data to agent directory
cp runs/detect/runs/detect/fruit_yolo26/weights/best.pt models/yolo_fruit.pt

## test screen identification
python main.py --mode debug --yolo-model models/yolo_fruit.pt

## SAC agent train
# 처음 시작 (모델 가중치 새로 생성, replay buffer도 초기화)
python main.py --mode train

# 이어서 학습 (모델 가중치 + replay buffer 모두 복원)
python main.py --mode train --resume models/sac_fruit/sac_fruit_final

# 특정 체크포인트에서 이어서 학습
python main.py --mode train --resume models/sac_fruit/sac_fruit_5000_steps

# 타임스텝 수 직접 지정
python main.py --mode train --resume models/sac_fruit/sac_fruit_final --timesteps 1000000

# 저장 파일 위치
#   모델 체크포인트 : models/sac_fruit/sac_fruit_{N}_steps.zip  (5,000 스텝마다)
#   최종 모델       : models/sac_fruit/sac_fruit_final.zip
#   replay buffer  : models/sac_fruit/replay_buffer.pkl         (5,000 스텝마다 + 종료 시)
#   에피소드 기록   : logs/tensorboard/episode_history.json      (매 에피소드, 누적)
#   학습 상태       : logs/tensorboard/training_state.json       (매 스텝)

## run dashboard server (http://localhost:8501)
streamlit run monitor/app.py

## done 처리된 거 확인
python -c "
import pickle, numpy as np
buf = pickle.load(open('models/sac_fruit/replay_buffer.pkl','rb'))
n = buf.buffer_size if buf.full else buf.pos
dones = buf.dones[:n,0]; rews = buf.rewards[:n,0]
print(f'done=True: {int(dones.sum())}개, reward<-50: {int((rews<-50).sum())}개')
"