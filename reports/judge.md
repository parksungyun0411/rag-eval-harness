# 답변 LLM 판정 (표본)

생성: 2026-12-30 09:22

## 판정 모델 `openai_compat:kakaocorp/kanana-1.5-8b-instruct-2505`

표본 50건, 파싱 성공 50건

| 항목 | 평균(1~5) | 통과율(≥4) | 95% CI (Wilson) |
|---|---|---|---|
| groundedness | 3.58 | 0.640 | [0.501, 0.759] |
| correctness | 3.88 | 0.880 | [0.762, 0.944] |
| helpfulness | 3.50 | 0.600 | [0.462, 0.724] |

## 판정 모델 `openai_compat:Qwen/Qwen3-4B`

표본 50건, 파싱 성공 49건

| 항목 | 평균(1~5) | 통과율(≥4) | 95% CI (Wilson) |
|---|---|---|---|
| groundedness | 4.35 | 0.837 | [0.710, 0.915] |
| correctness | 4.14 | 0.673 | [0.534, 0.788] |
| helpfulness | 4.41 | 0.857 | [0.733, 0.929] |

## 일치: `openai_compat:kakaocorp/kanana-1.5-8b-instruct-2505` 대 `openai_compat:Qwen/Qwen3-4B`

둘 다 파싱에 성공한 49건의 통과 여부

| 항목 | 일치율 | Cohen's kappa |
|---|---|---|
| groundedness | 0.694 | 0.229 |
| correctness | 0.714 | 0.226 |
| helpfulness | 0.714 | 0.319 |
