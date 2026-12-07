"""AI 코치: 운동 기록·루틴 관리 + 영상 분석 결과를 연결하는 로컬 에이전트.

- store.py      : SQLite 저장소 (프로필, 세트 기록, 루틴)
- program.py    : 루틴 생성·증량 규칙·추정 1RM (결정론적 계산)
- tools.py      : 에이전트가 부르는 도구 8개 + 한국어 결과 문장
- llm.py        : 로컬 Ollama 연결 (표준 라이브러리 urllib 만 사용)
- rule_agent.py : LLM 이 없을 때 쓰는 규칙 기반 한국어 의도 해석
- agent.py      : 대화 한 턴 실행 + 숫자 가드
"""
