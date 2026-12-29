# TF-IDF Document Search and Classification

영어 제품 리뷰를 대상으로 TF-IDF와 코사인 유사도를 직접 계산하여 관련 문서를 검색하고, 같은 벡터 표현을 활용한 문서 분류 성능과 BoW의 한계를 분석하는 프로젝트다.

긍정(1)과 부정(0)을 분류한다.

## 1. 구현 요약

### 개발 환경

- Python 3.10 이상
- NumPy
- Scikit-learn
- Matplotlib
- 의존성 명세 파일 `requirements.txt`

### 데이터 및 전처리

미션에서 허용한 영어 리뷰를 사용한다. 출처는 Kotzias, D. (2015), [Sentiment Labelled Sentences](https://doi.org/10.24432/C57604), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)이다. 본문의 리뷰 발췌 및 실험은 해당 데이터의 Amazon 휴대전화 리뷰를 선별·가공한 것이다.

```bash
python -m pip install -r requirements.txt
mkdir -p data/raw
curl -fL 'https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip' -o data/raw/uci.zip
python prepare_data.py
```

원본 ZIP의 SHA-256을 확인한 뒤 영문과 일부 문장부호 및 공백으로 된 문장을 선별했다. 건강 관련 표현과 부적절하거나 모호한 표현이 있는 6개 행을 추가로 제외했다. 식별 가능한 이름, 연락처, 건강정보가 없는지 검토하고 전처리 후 빈 문서와 중복을 뺀 첫 500건(긍정 261, 부정 239)을 사용한다. 원본 행 번호를 문서 ID로 유지한다. 생성 파일은 `data/processed/reviews.csv`이며 원본과 함께 Git에서 제외한다.

영문 소문자 변환, 특수문자 정제, 공백 기반 토큰화, 불용어 제거를 계획한다. 실제 적용한 문자 범위, 불용어 목록 및 동의어 처리 기준과 선정 근거는 구현 후 기록한다.

### TF-IDF

문서 $d$에서 단어 $t$의 출현 횟수를 $c(t,d)$, 전체 문서 수를 $N$, 단어가 등장하는 문서 수를 $df(t)$로 둔다.

$$TF(t,d)=c(t,d)$$

$$IDF(t)=\log\left(\frac{1+N}{1+df(t)}\right)+1$$

$$w(t,d)=TF(t,d)\times IDF(t)$$

가중치 벡터가 영벡터가 아니면 L2 노름으로 나눈다. 핵심 행렬 계산은 NumPy로 직접 구현할 예정이다.

### 문서 검색 및 분류

검색 대상 문서에서 구축한 어휘와 IDF를 쿼리에 동일하게 적용한다. NumPy로 코사인 유사도를 계산하여 상위 5개 문서의 점수, 문서 ID, 텍스트 스니펫을 반환한다.

$$\operatorname{cosine}(q,d)=\frac{q\cdot d}{\lVert q\rVert_2\lVert d\rVert_2}$$

분류 실험에는 Logistic Regression을 사용한다. 전체 데이터를 8:2로 분리하고 훈련 데이터에서만 어휘와 IDF를 학습한다.

### 실행 방법

구현 예정인 CLI의 사용 형식이다.

```bash
python main.py --query "battery life" --topk 5
```

아래는 출력 형식을 설명하기 위한 자리표시자다. 구현 후 실제 실행 결과로 교체한다.

```text
1. [<score>] <doc_id> <text_snippet>
2. [<score>] <doc_id> <text_snippet>
3. [<score>] <doc_id> <text_snippet>
4. [<score>] <doc_id> <text_snippet>
5. [<score>] <doc_id> <text_snippet>
```

## 2. 검증 및 실험 결과

### TF-IDF 검증

동일한 전처리 결과와 어휘 순서를 사용하는 Scikit-learn `TfidfVectorizer`를 비교 기준으로 사용한다.

| 항목 | 계획값 |
| --- | --- |
| sublinear_tf | False |
| smooth_idf | True |
| norm | l2 |
| use_idf | True |
| binary | False |
| 허용 최대 절대 오차 | 1e-6 이하 |

검증은 아직 수행하지 않았다. 실제 행렬 크기, 사용 설정, 최대·평균 절대 오차와 판정 결과를 `results/tfidf_validation.txt` 및 이 절에 기록할 예정이다.

### 분류 성능

| 항목 | 계획 또는 상태 |
| --- | --- |
| 모델 | Logistic Regression |
| Train/Test | 8:2 |
| random_state | 42 |
| 정확도 | 미측정 |
| Macro F1 | 미측정 |
| 혼동 행렬 | 미생성 |

실험 후 실제 데이터 규모와 분할 결과를 기록하고 `results/confusion_matrix.png`를 이 절에 삽입한다.

## 3. 한계와 개선 방향

실제 오분류 문서 5개 이상을 대상으로 정답, 예측, 관련 단어 및 오분류 원인을 분석한다. 공개 가능한 내용만 인용한다.

어순 무시, 문맥 손실, 다의어 및 동의어 처리의 한계를 실험 결과와 연결하여 설명하고 후속 학습 방향을 정리한다.

## 과제 문서

- [과제 명세](mission_info.md)
- [요구사항 분석 및 개발 계획](top_down.md)
