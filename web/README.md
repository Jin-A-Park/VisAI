# VisAI 웹 실습

브라우저에서 실제로 학습되는 소형 신경망 엔진과 고장 시나리오. 첫 실습은 비교 단계까지 해볼 수 있고, 예측과 채점은 아직 없다.

Node.js 24 이상이 필요하다.

```bash
npm ci
npm run dev         # 실습 화면
npm run drafts      # 타임라인 초안 비교
npm test            # 기울기 검사, 재생·분기, 시나리오 빠른 확인
npm run typecheck
npm run validate    # 시드 20개로 시나리오 검증 (약 1분)
npm run bench       # 브라우저 측정 페이지
npm run bench -- --host   # 같은 Wi-Fi의 휴대폰에서 열기
```

| 위치 | 내용 |
| --- | --- |
| `src/engine/` | 수학 함수, 난수, 데이터, 신경망, 저장·분기·재생 |
| `src/scenarios/` | 시나리오 설정 3개 |
| `src/worker/` | 학습을 돌리고 명령을 받는 Web Worker |
| `src/lab/` | 실습 화면 |
| `drafts/` | 고르기 전에 비교한 차트 초안 |
| `validation/` | 시드별 검증 결과 |

설계 이유와 측정값은 [1단계 기록](../docs/design/stage-1-engine.md)과 [2단계 기록](../docs/design/stage-2-lab.md)에 있다.
