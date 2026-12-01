# GameContextQA

이름 후보와 확인된 표기 범위를 관리하고, 태그·변수를 복원한 뒤 번역 결과를 검수하는 로컬 작업실입니다. Python 3.13, SQLite, HTML·CSS·JavaScript를 사용합니다. 기본 데모는 자체 작성 예문으로 실행합니다.

## 시작

PowerShell에서 저장소 루트로 이동해 실행합니다.

```powershell
py -3.13 -B src/translation_workspace.py --raw-csv examples/demo.csv --english-column english --id-column source_id --data runtime/demo --nlp off
```

브라우저에서 `http://127.0.0.1:8765/`를 열면 분류·사전, 전처리·번역, 품질유지 화면을 볼 수 있습니다. 이 명령은 분류와 준비까지만 실행하므로 초기에는 번역 결과가 비어 있습니다. 번역 요청을 보낼 때는 실행 명령에 `--prompt-key`를 추가하고 콘솔의 숨김 입력을 사용합니다. 로컬 상태와 작업 자료는 `runtime/`에 생성됩니다.

- `src/classifier_v2.py`에서 후보·구간을 분석하고, `src/prepare_classifier_input.py`에서 보호 토큰과 표기 안내를 구성합니다.
- `src/translate_prepared_pilot.py`에서 응답 ID와 토큰을 검증하고, `src/maintain_prepared_quality.py`에서 품질 경고를 집계합니다.
- spaCy를 사용하는 경우 `spacy`와 `en_core_web_sm`을 별도로 설치합니다. 분류기 판정 비교의 10,613개 고정 후보 구간 실험은 규칙 기반 연결기 결과입니다.
- `tools/reextract_games.py`는 로컬 추출 도구입니다. Unity 에셋 추출에는 UnityPy가 필요합니다. 추출 결과는 `game_text_reextract/`에 생성됩니다.

## 공개 집계

| 자료 | 무엇을 확인할 수 있나 |
|---|---|
| `results/classifier_before.json`, `classifier_after.json` | 돌록 연결기에서 같은 후보 구간을 비교한 판정과 검수 대기 묶음 |
| `results/risk_totals.csv`, `full_comparison_counts.csv` | 두 게임의 원문 위험 신호와 동일·변경·미번역 작업 수 |
| `results/doloc_term_sensitivity.csv`, `doloc_term_transitions.csv` | 돌록 위험군 본문 용어 425출현의 대상별 민감도와 전체 판정 전이 |
| `results/doloc_v4_metrics.csv`, `sun_haven_v5_metrics.csv` | 명시된 버전별 참조 평가. chrF 계열 점수는 표현 유사도입니다. |
| `results/title_v6_summary.txt` | 제목 승인 표기만 추가한 재실행 범위와 경고·미번역 집계 |

집계마다 버전과 분모가 다릅니다. v4·v5 참조 점수와 v6의 제목 재실행 결과를 같은 실험 조건으로 합산하지 않습니다. 공개한 수치는 참조 표기나 자동 검사 결과이며, 인간 채점에 의한 전체 의미 정확도는 미측정입니다.

## 통계 재계산

아래 명령은 별도로 보유한 로컬 실험 파일을 사용합니다. `--tasks`는 점수 산출 당시의 표기 힌트를 포함한 동결 JSONL입니다. 참조 CSV는 `game,source_id,english,reference_ko` 열을 사용하고, 동일 출현 ID와 영어 원문이 연결될 때만 분모에 포함합니다. 여러 조건을 비교할 때 같은 입력과 참조를 사용하세요.

```powershell
py -3.13 -B analysis/recount.py --tasks private_data/prepared_tasks.jsonl --scores private_data/openai_markers_only_scores.json private_data/openai_prepared_scores.json --references private_data/reference.csv --output runtime/recount.csv
py -3.13 -B analysis/recount_classifier.py --occurrences private_data/02_occurrences.csv --review-queue private_data/01_review_queue.csv --priority-queue private_data/04_priority_queue.csv
```

첫 스크립트는 구조 보존, 지정 표기 문자열 포함률, 한국어 참조 문자 F2를 집계하고 미번역 포함·제외 값을 모두 기록합니다. 두 번째 스크립트는 출현 판정과 검수 묶음을 집계합니다. 공개 집계 파일은 원본 실험에서 뽑은 수치이며 배포 데모만으로 동일한 실험 수치를 생성할 수 없습니다.

## 오프라인 검사

```powershell
py -3.13 -B src/test_prepared_quality_offline.py
```

저장소에는 실행 코드, 자체 작성 데모, 집계 수치가 들어 있습니다. 게임 원문·한국어판·번역 출력, 행별 실험 자료, 로컬 DB·자격증명은 보유한 컴퓨터에서 관리합니다.
