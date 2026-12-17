# RL Auto-Scaler for Docker Swarm & Kubernetes (PyTorch Q-Learning & MDP)

PyTorch 기반 **Q-Learning (Double DQN & Tabular Q-Learning)** 과 **마르코프 의사 결정 과정(MDP)** 을 이용해 **Docker Swarm** 및 **Kubernetes(Deployment)** 워크로드를 자동 스케일링하여 **실제 클라우드 자원 비용(vCPU·메모리·Spot 할인)** 을 최소화하면서 **SLA 성능(응답 지연시간/CPU 여유율)** 을 유지·향상시키는 강화학습 오토스케일러입니다.

---

## 1. MDP(마르코프 의사 결정 과정) 설계

$$\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma)$$

- **상태 공간 $\mathcal{S} \in [0, 1]^6$** (`mdp/definitions.py` - `AutoScalerState`)
  1. `replicas_norm`: 현재 레플리카 수 (`[min_replicas, max_replicas]` 정규화)
  2. `cpu_norm`: 서비스 컨테이너 평균 CPU 사용률
  3. `mem_norm`: 서비스 컨테이너 평균 메모리 사용률
  4. `latency_ratio`: SLA 목표 지연시간 대비 현재 응답시간 비율 (`latency_ms / sla_latency_ms`)
  5. `req_norm`: 현재 초당 요청 수(RPS) 정규화 값
  6. `req_trend`: 직전 스텝 대비 트래픽 변화율 (급증/급감 추세 반영 -> 선제적 스케일링 가능)

- **행동 공간 $\mathcal{A}$** (`ActionSpace`)
  - 이산 레플리카 증감 행동: `{-2, -1, 0, +1, +2}` (최소/최대 레플리카 범위로 클리핑)

- **보상 함수 $R(s, a, s')$** (`RewardFunction` + `ResourceCostModel`)
  - **성능(SLA) 항**: 응답 지연시간이 SLA 이하이면 보너스(`+1.0`), 초과 시 위반 페널티 및 초과 지연 비례 페널티, CPU 과부하(`> 80%`) 페널티
  - **실제 자원 비용(Real Cost) 항 (방식 A — 정규화 비용 보상 + 실제 USD 리포팅)**:
    - 레플리카별 할당 자원(`vCPU`, `Memory GiB`), 클라우드 시간당 단가(`aws_eks_fargate_seoul`, `aws_eks_fargate_us_east`, `gke_autopilot_seoul`, `azure_aks_koreacentral`, `custom`), Spot 노드 비율·할인율로 스텝당 실제 비용($) 계산:
      $$\text{cost}_{\text{step}}(\$) = \text{replicas} \times (\text{vCPU} \cdot P_{\text{vcpu}} + \text{GiB} \cdot P_{\text{mem}}) \times (1 - r_{\text{spot}} d_{\text{spot}}) \times \frac{\Delta t}{3600}$$
    - Q-러닝 학습 안정성을 위해 On-Demand 최대 레플리카 비용 대비 비율로 정규화(`-w_cost * cost_step / max_on_demand_cost_step`)하여 보상에 반영하고, 평가·운영 로그에는 실제 **시간당/월간 환산 비용($/mo)** 을 출력합니다.
    - Kubernetes 환경에서는 Deployment의 실제 `resources.requests`와 Pod가 스케줄된 Node의 Spot/Preemptible 라벨을 자동 감지해 실시간 비용에 반영합니다.
  - **안정성(Stability) 항**: 불필요한 잦은 스케일링(Thrashing) 및 경계 초과 행동에 대한 소폭 페널티

- **Q-Learning 업데이트 (PyTorch)**
  - **Double DQN (`agents/dqn.py`)**: PyTorch `nn.Module` Q-네트워크, Experience Replay Buffer, Target Network(Polyak Soft Update), Huber(Smooth L1) Loss로 Bellman 최적 방정식 학습:
    $$y_t = r_t + \gamma Q_{\theta^-}\Big(s_{t+1}, \arg\max_{a'} Q_\theta(s_{t+1}, a')\Big)$$
  - **Tabular Q-Learning (`agents/tabular_q.py`)**: PyTorch `torch.Tensor` Q-테이블과 이산화된 MDP 상태로 표준 Q-러닝 업데이트 수행:
    $$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_t + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t) \right]$$

---

## 2. 모델 구조 (Model Architecture)

동일한 MDP 인터페이스(`BaseAgent`) 위에서 두 가지 PyTorch 기반 Q-Learning 모델과 규칙 기반 비교 기준선(Baseline)을 제공합니다.

### 2.1 PyTorch Double DQN (`agents/dqn.py`)

연속 상태 벡터 $s \in [0, 1]^6$을 입력받아 각 스케일링 행동 $a \in \{-2, -1, 0, +1, +2\}$의 기대 누적 보상 $Q_\theta(s, a)$를 추정하는 신경망 구조입니다.

```text
State Vector s (dim=6)
  │  [replicas_norm, cpu_norm, mem_norm, latency_ratio, req_norm, req_trend]
  ▼
Linear(6 → 128) + ReLU      (Kaiming Uniform 초기화)
  ▼
Linear(128 → 128) + ReLU    (Kaiming Uniform 초기화)
  ▼
Linear(128 → 5)
  ▼
Q-Values [Q(s, -2), Q(s, -1), Q(s, 0), Q(s, +1), Q(s, +2)]
  └─▶ argmax_a Q(s, a)  (추론 시 최적 스케일링 행동 선택)
```

- **이중 네트워크(Online / Target Network)**:
  - **Online Network ($Q_\theta$)**: 매 스텝 행동 선택과 경사 하강법 업데이트에 사용
  - **Target Network ($Q_{\theta^-}$)**: TD 타깃 계산에 사용하여 Q값 과대추정 및 발산 방지
  - **Polyak Soft Update**: 매 그래디언트 스텝마다 $\theta^- \leftarrow (1 - \tau)\theta^- + \tau\theta$ ($\tau = 0.005$)로 부드럽게 동기화
- **Experience Replay Buffer (`ReplayBuffer`)**:
  - 최근 전이 $(s, a, r, s', \text{done})$를 FIFO 버퍼(최대 `50,000`개)에 저장 후 무작위 미니배치(`batch_size=64`) 샘플링으로 샘플 간 시간적 상관관계 제거
- **손실 함수 및 최적화**:
  - `Smooth L1 (Huber) Loss` + `Adam(lr=5e-4)` + Gradient Norm Clipping(`max_norm=5.0`)

| 항목 | 기본값 (`DQNConfig`) | 설명 |
| :--- | :--- | :--- |
| `hidden_dims` | `(128, 128)` | 은닉층 차원 |
| `learning_rate` | `5e-4` | Adam 학습률 |
| `gamma` | `0.96` | 미래 보상 할인율 |
| `batch_size` / `buffer_capacity` | `64` / `50,000` | 리플레이 미니배치 및 버퍼 크기 |
| `min_buffer_size` | `500` | 학습 시작 전 최소 경험 수집량 |
| `tau` | `0.005` | Target Network Polyak 소프트 업데이트 계수 |
| `epsilon_start` → `epsilon_end` | `1.0` → `0.05` | $\epsilon$-greedy 탐험률 선형 감쇠 범위 |

### 2.2 PyTorch Tabular Q-Learning (`agents/tabular_q.py`)

- **상태 이산화 (`StateDiscretizer`)**: 6차원 연속 상태를 각 차원별 `(5, 5, 3, 4, 5, 3)` 구간으로 분할하여 총 `4,500`개의 이산 상태 인덱스로 매핑합니다.
- **Q-Table 텐서**: `torch.zeros((4500, 5), dtype=torch.float32)` 테이블에 표준 Q-Learning 벨만 업데이트를 직접 적용합니다.

### 2.3 Rule-Based Auto-Scaler (`agents/base.py`)

- RL 모델 성능 비교용 임계값 기반 베이스라인입니다 (`CPU >= 92%` 또는 지연시간 `>= 1.25×SLA` 시 `+2`, `CPU >= 72%` 또는 `>= 0.85×SLA` 시 `+1`, `CPU <= 32%` 및 지연시간 `<= 0.55×SLA` 시 `-1`).

---

## 3. 학습 루프 (Training Loop)

학습 루프는 `train.py`에 구현되어 있으며, 시뮬레이터(`--env simulator`)와 실제 Docker Swarm(`--env swarm`) 모두 동일한 인터페이스로 동작합니다.

```text
[초기화] 환경(Simulator/Swarm) & 에이전트(DQN/Tabular) 생성 → Rule-Based 기준 성능 측정
   │
   ▼
[외부 루프: for episode in 1..episodes]
   │  obs = env.reset()  (새 트래픽 패턴 및 초기 레플리카 설정)
   │
   ├─▶ [내부 스텝 루프: while not done] (기본 200 steps)
   │      1. 행동 선택: action = agent.select_action(obs, deterministic=False)   # ε-greedy
   │      2. 환경 전이: next_obs, reward, terminated, truncated, info = env.step(action)
   │      3. Q-업데이트: agent.update(obs, action, reward, next_obs, terminated)
   │           ├─ (DQN) 버퍼 저장 → 미니배치 샘플링 → Double DQN 타깃 → Huber Loss → Soft Sync
   │           └─ (Tabular) 상태 이산화 → Q-Table 벨만 업데이트
   │      4. 상태 갱신: obs = next_obs, 보상/레플리카/SLA 위반/지연시간 누적
   │
   ├─▶ 에피소드 지표 기록 (return, mean_replicas, sla_violation_pct, latency, loss, epsilon)
   │
   └─▶ [주기적 검증: 매 eval_interval 에피소드]
          고정 검증 시나리오에서 deterministic=True(ε=0) 평가
          → 최고 검증 보상 갱신 시 best_{agent}.pt 저장
   │
   ▼
[학습 종료] last_{agent}.pt, history_{agent}.json, training_curves_{agent}.png 저장
```

### 핵심 설계 포인트

1. **Truncation vs 치명적 장애 종료(Termination) 구분**:
   - 정상 연속 운영 중 고정 에피소드 길이 도달(`truncated=True`) 시에는 `terminated=False`를 유지하여 다음 상태 가치 $\gamma Q(s', a')$ 부트스트래핑이 끊기지 않도록 합니다.
   - 반면 라이브 Docker Swarm 환경(`DockerSwarmLiveEnv`)에서 **연속 10회(`max_consecutive_outages=10`) 이상 모든 HTTP 프로브가 타임아웃/실패**하면 서비스 완전 불능의 치명적 장애로 간주하여 `terminated=True`로 에피소드를 즉시 실패 종료하고 추가 터미널 페널티(`-20.0`, `outage_terminal_penalty`)를 부여합니다.
2. **선형 $\epsilon$-greedy 탐험 감쇠**: 전체 학습 스텝의 약 55%(DQN) / 65%(Tabular) 동안 $\epsilon$을 `1.0`에서 `0.05`로 선형 감소시켜 초기에는 다양한 레플리카·트래픽 조합을 폭넓게 탐험하고 후반에는 학습된 정책을 정교화합니다.
3. **고정 시드 검증 및 Best 체크포인트 선별**: 학습 중 탐험 노이즈와 무관하게 공정한 정책 품질을 판단하기 위해, 매 `eval_interval`(기본 25) 에피소드마다 고정 시드의 5개 검증 트래픽 시나리오에서 결정적 정책으로 평가하여 최고 성능 모델(`best_{agent}.pt`)을 자동 보관합니다.
4. **실시간 온라인 파인튜닝 지원**: `deploy_autoscaler.py --online-update` 옵션을 사용하면 실제 Docker Swarm 운영 중에도 동일한 `select_action → env.step → agent.update` 루프로 온라인 추가 학습 후 체크포인트를 갱신할 수 있습니다.

---

## 4. 디렉토리 구조

```text
rl_for_auto_scaler/
├── config.py               # MDP, 시뮬레이터, Docker Swarm, DQN/Tabular 하이퍼파라미터
├── mdp/
│   ├── cost_model.py       # 클라우드 vCPU/메모리 단가표 + Spot 할인 기반 실제 비용 모델 (USD)
│   ├── definitions.py      # AutoScalerState, ActionSpace, RewardFunction, StateDiscretizer
│   ├── simulator_env.py    # 오프라인 고속 학습용 클러스터 시뮬레이터 (웜업 지연, 큐잉 지연, 트래픽 패턴)
│   ├── swarm_env.py        # 실제 Docker Swarm SDK 연동 환경 (service.scale, container stats, HTTP probe)
│   └── k8s_env.py          # 실제 Kubernetes 연동 환경 (Deployment scale, metrics-server, Spot 감지, HTTP probe)
├── agents/
│   ├── base.py             # BaseAgent 인터페이스 및 임계값 기반 RuleBasedAutoScaler 베이스라인
│   ├── dqn.py              # PyTorch Double DQN 에이전트 (QNetwork, ReplayBuffer)
│   └── tabular_q.py        # PyTorch Tensor 기반 Tabular Q-Learning 에이전트
├── swarm_app/
│   ├── app.py              # CPU 부하 시뮬레이션 가능한 샘플 Flask 마이크로서비스
│   ├── Dockerfile          # 샘플 서비스 컨테이너 이미지 정의
│   ├── docker-stack.yml    # Docker Swarm Stack 배포 매니페스트
│   └── load_generator.py   # 파형/버스트 트래픽 부하 생성기
├── k8s_app/
│   ├── deployment.yaml     # Kubernetes Deployment 매니페스트 (requests/limits, readiness/liveness probe)
│   ├── service.yaml        # Kubernetes Service 매니페스트 (port 8080)
│   └── rbac.yaml           # In-cluster 실행용 최소 권한 ServiceAccount / Role / RoleBinding
├── train.py                # 시뮬레이터 또는 라이브 Swarm 학습 스크립트
├── evaluate.py             # 학습된 RL 정책 vs 규칙 기반 베이스라인 비교 평가 및 차트 생성
├── deploy_autoscaler.py    # 학습된 모델을 실제 Docker Swarm에 적용하는 실시간 오토스케일러
└── tests/
    └── test_autoscaler.py  # 단위 및 통합 테스트
```

---

## 5. 빠른 시작 (로컬 시뮬레이터 학습 및 평가)

워크스페이스 루트(`rl-lab/`)에서 실행합니다 (`uv` 환경 기준 `uv run python3 ...` 또는 `python3 ...`).

```bash
# 1) PyTorch Double DQN 학습 (오프라인 Swarm 시뮬레이터 → artifacts/best_dqn.pt 생성)
uv run python3 -m rl_for_auto_scaler.train --agent dqn --episodes 300

# 2) PyTorch Tabular Q-Learning 학습 (비교용)
uv run python3 -m rl_for_auto_scaler.train --agent tabular --episodes 500

# 3) 규칙 기반(Rule-Based) 베이스라인 vs RL 모델 비용/성능 비교 평가
uv run python3 -m rl_for_auto_scaler.evaluate \
  --dqn-checkpoint rl_for_auto_scaler/artifacts/best_dqn.pt \
  --tabular-checkpoint rl_for_auto_scaler/artifacts/best_tabular.pt
```

---

## 6. 실제 Docker Swarm 환경 배포 및 실행

> [!IMPORTANT]
> `rl_for_auto_scaler/artifacts/`는 `.gitignore`에 포함되어 있어 체크포인트 파일(`best_dqn.pt`)이 기본으로 존재하지 않습니다.
> **먼저 1단계(사전 학습)를 실행해 체크포인트를 생성**하거나, 사전 학습 없이 바로 온라인 학습을 시작하려면 `--checkpoint`를 생략하고 `--online-update` 옵션을 사용하세요.

```bash
# 1) 오프라인 사전 학습으로 체크포인트(best_dqn.pt) 생성 (약 1분 소요)
uv run python3 -m rl_for_auto_scaler.train --agent dqn --episodes 300

# 2) Docker Swarm 초기화 (이미 활성화되어 있으면 생략)
docker swarm init

# 3) 샘플 웹 서비스 이미지 빌드
docker build -t rl-autoscaler-web:latest rl_for_auto_scaler/swarm_app

# 4) Docker Swarm 스택 배포 (서비스명: rl_autoscaler_web) 및 기동 대기
docker stack deploy -c rl_for_auto_scaler/swarm_app/docker-stack.yml rl_autoscaler
# REPLICAS가 2/2가 될 때까지 확인 (약 2~3초 소요)
docker service ls
```

서비스가 `2/2`로 기동된 뒤, **두 개의 터미널에서 동시에** 부하 생성기와 RL 오토스케일러를 실행합니다.

```bash
# [터미널 A] 동적 트래픽 부하 생성기 실행
uv run python3 rl_for_auto_scaler/swarm_app/load_generator.py \
  --url http://localhost:8080/work --pattern wave --min-rps 10 --max-rps 120
```

```bash
# [터미널 B] 학습된 PyTorch DQN 모델로 실제 Docker Swarm 실시간 오토스케일링 실행
uv run python3 -m rl_for_auto_scaler.deploy_autoscaler \
  --agent dqn \
  --checkpoint rl_for_auto_scaler/artifacts/best_dqn.pt \
  --service-name rl_autoscaler_web \
  --service-url http://localhost:8080/work \
  --step-interval 10

# (선택) 사전 학습 체크포인트 없이 바로 온라인 학습 시작:
# uv run python3 -m rl_for_auto_scaler.deploy_autoscaler --agent dqn --online-update
```

> **부하 튜닝 팁 (Apple Silicon / OrbStack 등 고성능 로컬 환경)**
> 로컬 CPU가 빨라 `--max-rps 80`에서 p95 지연시간이 200ms 미만으로 유지되면 스케일업이 적게 발생할 수 있습니다.
> 스케일업·다운 동작을 뚜렷하게 확인하려면 `load_generator.py`의 `--max-rps 150~200`으로 올리거나 `docker-stack.yml`의 `WORK_ITERATIONS`를 `60000` 이상으로 높여 테스트하세요.

종료 후 스택 정리:
```bash
docker stack rm rl_autoscaler
```

---

## 7. Kubernetes 환경 배포 및 실행

OrbStack 내장 Kubernetes, `kind`, `minikube`, EKS, GKE 등 표준 Kubernetes 클러스터에서 동일하게 동작합니다.
실시간 Pod CPU/메모리 수집을 위해 클러스터에 **`metrics-server`** 가 활성화되어 있어야 합니다.

```bash
# 1) 오프라인 사전 학습으로 체크포인트(best_dqn.pt) 생성 (아직 없는 경우)
uv run python3 -m rl_for_auto_scaler.train \
  --agent dqn --episodes 300 --cost-provider aws_eks_fargate_seoul

# 2) 샘플 웹 서비스 이미지 빌드 (로컬 OrbStack/Docker 공유 이미지)
docker build -t rl-autoscaler-web:latest rl_for_auto_scaler/swarm_app

# 3) Kubernetes 매니페스트 배포 (Deployment + Service + RBAC)
kubectl apply -f rl_for_auto_scaler/k8s_app/
kubectl rollout status deployment/rl-autoscaler-web

# 4) (필요 시) 서비스 포트 포워딩 (LoadBalancer localhost:8080 미지원 환경)
# kubectl port-forward svc/rl-autoscaler-web 8080:8080
```

Deployment가 준비(`2/2`)되면 **두 개의 터미널에서 동시에** 부하 생성기와 K8s RL 오토스케일러를 실행합니다.

```bash
# [터미널 A] 동적 트래픽 부하 생성기 실행
uv run python3 rl_for_auto_scaler/swarm_app/load_generator.py \
  --url http://localhost:8080/work --pattern wave --min-rps 10 --max-rps 120
```

```bash
# [터미널 B] Kubernetes Deployment 실시간 RL 오토스케일링 실행
uv run python3 -m rl_for_auto_scaler.deploy_autoscaler \
  --backend k8s \
  --agent dqn \
  --checkpoint rl_for_auto_scaler/artifacts/best_dqn.pt \
  --namespace default \
  --deployment-name rl-autoscaler-web \
  --pod-selector app=rl-autoscaler-web \
  --service-url http://localhost:8080/work \
  --cost-provider aws_eks_fargate_seoul \
  --step-interval 15

# (선택) Kubernetes 라이브 환경에서 직접 온라인 학습:
# uv run python3 -m rl_for_auto_scaler.train --env k8s --agent dqn --episodes 10 --step-interval 15
```

종료 후 리소스 정리:
```bash
kubectl delete -f rl_for_auto_scaler/k8s_app/
```

---

## 8. 테스트 실행

```bash
python3 -m pytest rl_for_auto_scaler/tests/test_autoscaler.py -v
```
