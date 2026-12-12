# Agentic AI 사진·동영상 분류기

사진·동영상을 AI 에이전트가 스스로 분석해 분류·정리하고, 웹 갤러리 업로드 패키지까지 만드는 과제 프로젝트.

## 핵심 원칙

### 1. LLM이 판단의 중심
- LLM(Claude API)이 전체 과정을 판단하는 핵심 엔진이다.
- 다음 기능은 각각 독립된 도구(tool)로 만들고, **에이전트가 스스로 골라 호출한다.**
  - 파일 읽기
  - EXIF 분석
  - 이미지 분석
  - 중복·화질 검사
  - 폴더 정리
  - 업로드 패키지 생성

### 2. 상태와 근거를 남긴다
- 단계마다 상태를 `runs/<시각>/state.json`에 저장한다.
- 모든 판단과 근거를 `runs/<시각>/`의 `agent_log.jsonl`과 `report.md`에 남긴다.

### 3. 사용자 확인은 최소화
- 애매한 파일은 묻지 않고 `_review/` 폴더로 보내고 이유를 기록한다.

### 4. 분류 구조
- 기본 구조: **주제 > 소주제 > 날짜**
- 설정으로 켜고 끌 수 있는 항목:
  - 날짜 깊이: 연 / 월 / 일
  - 세분류: 인물·풍경·서류·광고 등

### 5. 메타데이터가 부족하면 AI가 추정
- 다음 경우 이미지 내용으로 AI가 추정하고 **근거를 기록한다.**
  - EXIF 날짜가 없음
  - EXIF 날짜가 왜곡됨
  - GPS가 없음

## 장기 목표
- 분류 결과를 가상서버 웹 갤러리에 올린다.
- 업로드는 `Uploader` 인터페이스로 분리한다.

## 과제 제출물
- [ ] Public GitHub 저장소: https://github.com/paulchung211/media_organizer
- [ ] 소스코드
- [ ] 샘플 데이터 (사진 약 680장, 동영상 25개)
- [ ] `requirements.txt`
- [ ] `README.md`
- [ ] `presentation/발표자료.pdf`

## 폴더 구조 (초안)

| 경로 | 용도 |
|---|---|
| `main.py`, `config.yaml` | 실행 명령과 설정 |
| `agent/` | 에이전트 본체 (Claude API 호출 루프, 상태·예산·보고서, 분석·정리 도구) |
| `tools/` | 에이전트가 호출하는 기본 도구 (원본을 읽기만 함) |
| `scripts/` | 샘플 생성, 정확도 평가 |
| `tests/` | pytest |
| `samples/photos/`, `samples/videos/` | 샘플 데이터 |
| `runs/<시각>/` | 실행별 state.json, agent_log.jsonl, report.md (git 제외) |
| `examples/run_01/` | 전체 실행 기록(교수님 확인용, `--demo`가 재생) |
| `examples/guideline_ab/` | review 지침 비교 실험 결과 |
| `experiments/` | GPS 모순 시험 세트와 정답표, 실험 실행 기록 |
| `prompts/` | 과제 지시서 |
| `docs/` | 실행별 평가 기록, 실행 화면(`docs/screenshots/`) |
| `presentation/` | 발표 자료 (`발표자료.pptx`, `발표자료.pdf`) |
| `output/` | 분류 결과 (실행 시 생성, git 제외) |
