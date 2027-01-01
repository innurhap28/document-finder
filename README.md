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

검색 CLI는 `main.py`, 전처리·검색·분류 코드는 `document_searcher/`, 테스트는 `tests/`에 있다. 아래 명령은 저장소 루트에서 실행한다. 의존성 설치 후 `python -m unittest`로 테스트할 수 있다.

### 데이터 및 전처리

미션에서 허용한 영어 리뷰를 사용한다. 출처는 Kotzias, D. (2015), [Sentiment Labelled Sentences](https://doi.org/10.24432/C57604), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)이다. 본문의 리뷰 발췌 및 실험은 해당 데이터의 Amazon 휴대전화 리뷰를 선별·가공한 것이다.

```bash
python -m pip install -r requirements.txt
mkdir -p data/raw
curl -fL 'https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip' -o data/raw/uci.zip
python -m document_searcher.prepare_data
```

원본 ZIP의 SHA-256을 확인한 뒤 영문과 일부 문장부호 및 공백으로 된 문장을 선별했다. 건강 관련 표현과 부적절하거나 모호한 표현이 있는 6개 행을 추가로 제외했다. 식별 가능한 이름, 연락처, 건강정보가 없는지 검토하고 전처리 후 빈 문서와 중복을 뺀 첫 500건(긍정 261, 부정 239)을 사용한다. 원본 행 번호를 문서 ID로 유지한다. 생성 파일은 `data/processed/reviews.csv`이며 원본과 함께 Git에서 제외한다.

검색어와 리뷰를 같은 단위로 세기 위해 영문자와 숫자 이외의 연속 문자를 공백으로 바꾸고 소문자로 변환한 뒤 공백으로 나눈다. 문장부호 양옆의 단어가 붙지 않도록 하고 제품 번호에 쓰이는 숫자는 보존한다. 영어는 공백이 대체로 단어 경계와 일치한다. 한국어에서는 조사와 어미가 붙어 같은 단어가 여러 형태로 나뉘므로 형태소 분석으로 분리하는 편이 유리하다.

주제나 감정을 구별하기 어려운 관사·접속사·전치사·be동사 형태인 `a an the and or of for in on to is are was were`를 제거한다. 부정어 `not`과 반복 횟수는 유지한다. 문맥에 따라 유의어의 의미와 강도가 달라질 수 있어 동의어를 일괄 통합하지 않는다.

### TF-IDF

문서 $d$에서 단어 $t$의 출현 횟수를 $c(t,d)$, 전체 문서 수를 $N$, 단어가 등장하는 문서 수를 $df(t)$로 둔다.

$$TF(t,d)=c(t,d)$$

$$IDF(t)=\log\left(\frac{1+N}{1+df(t)}\right)+1$$

$$w(t,d)=TF(t,d)\times IDF(t)$$

정렬한 어휘를 열로, 문서를 행으로 두고 NumPy 배열에 출현 횟수를 누적한다. TF는 반복된 단어에 더 큰 값을 준다. 각 열의 0이 아닌 행 수로 계산한 IDF는 여러 문서에 흔한 단어의 상대적 비중을 낮춘다. 두 값을 열별로 곱하고 영벡터를 제외한 각 행을 L2 노름으로 나눈다.

### 문서 검색 및 분류

검색 대상 문서에서 구축한 어휘와 IDF를 쿼리에 동일하게 적용한다. NumPy로 코사인 유사도를 계산하여 상위 5개 문서의 점수, 문서 ID, 텍스트 스니펫을 반환한다.

$$\operatorname{cosine}(q,d)=\frac{q\cdot d}{\lVert q\rVert_2\lVert d\rVert_2}$$

정규화한 벡터는 내적만으로 방향의 유사도를 구할 수 있다. 예를 들어 (3, 4)와 (1, 0)의 유사도는 3 / (5 × 1) = 0.6이다. 미등록 단어는 무시하며 영벡터의 점수는 0으로 둔다. 동점은 문자열 ID 오름차순으로 정렬한다.

분류 실험에는 Logistic Regression을 사용한다. 전체 데이터를 8:2로 분리하고 훈련 데이터에서만 어휘와 IDF를 학습한다.

### 실행 방법

데이터 준비 후 저장소 루트에서 검색한다. 출력 순서는 유사도, 문서 ID, 원문 앞 120자다.

```bash
python main.py --query "battery life" --topk 5
```

```text
0.737320	373	Battery life is also great!
0.684846	266	Battery life is real good.
0.626232	577	The battery life is highly unacceptable.
0.570827	406	I especially love the long battery life.
0.550603	353	Comfortable, Nice Range, Good Battery Life.
```

다음 명령으로 검증 로그와 혼동 행렬을 다시 생성하고 분류 지표와 오분류 ID를 확인한다.

```bash
python -m document_searcher.experiment
```

## 2. 검증 및 실험 결과

### TF-IDF 검증

동일한 전처리 결과와 어휘 순서를 사용하는 Scikit-learn `TfidfVectorizer`를 비교 기준으로 사용한다.

| 항목 | 설정값 |
| --- | --- |
| sublinear_tf | False |
| smooth_idf | True |
| norm | l2 |
| use_idf | True |
| binary | False |
| 허용 최대 절대 오차 | 1e-6 이하 |

이미 토큰화한 목록을 그대로 반환하는 `analyzer`를 사용했다. [검증 로그](results/tfidf_validation.txt)에서 행렬 크기(500 × 1,068)와 단어별 열 번호가 일치했고 최대 절대 오차는 2.220446049250313e-16, 평균 절대 오차는 9.792416565514021e-20이었다. 최대 오차가 허용치 이내여서 통과했다.

### 분류 성능

Logistic Regression과 계층 분할에 모두 `random_state=42`를 사용했다. 훈련 400건(부정 191, 긍정 209)과 평가 100건(부정 48, 긍정 52)으로 나눴다. 평가 정확도는 **82%**, 두 범주의 F1을 동일한 비중으로 평균한 **Macro F1은 0.818841**이었다.

![행은 정답, 열은 예측이다. 부정 48건 중 37건, 긍정 52건 중 45건을 맞혔다.](results/confusion_matrix.png)

부정을 긍정으로 예측한 경우가 11건으로 반대 방향의 7건보다 많았다.

## 3. 한계와 개선 방향

### 오분류 사례

평가 문서의 토큰을 훈련 어휘와 대조했다. 어휘 누락은 직접 확인한 결과이며 문맥이 예측에 미친 영향은 가능한 설명이다.

| 문서 ID | 정답 → 예측 | BoW 표현에서 잃은 정보 |
| --- | --- | --- |
| 229 | 부정 → 긍정 | `not that great`에서 부정이 평가를 뒤집는다. 단어별 빈도에는 `not`이 `great`를 수식하는 관계가 없다. |
| 287 | 부정 → 긍정 | `wouldn't`가 `wouldn`과 `t`로 분리돼 `recommend`를 부정하는 구절이 하나의 특성으로 남지 않았다. |
| 385 | 긍정 → 부정 | `magical`과 `help`가 모두 훈련 어휘에 없어 영벡터가 됐다. 모델은 절편만으로 분류했다. |
| 418 | 부정 → 긍정 | `cheaply made`에서 품질을 비판하는 `cheaply`가 미등록 단어라서 `made`만 남았다. |
| 262 | 긍정 → 부정 | 작동에 만족한다는 핵심 단서 `flawlessly`가 빠져 `worked`만으로는 작동 상태를 구별하기 어렵다. |
| 481 | 긍정 → 부정 | 문제가 없을 것이라는 기대를 표현했지만 `problems`와 앞선 부정 표현의 관계가 사라졌다. 긍정 단서 `worthwhile`도 훈련 어휘에 없었다. |

### 개선 방향

검색에서도 배터리 수명을 칭찬한 373번과 비판한 577번이 모두 상위에 올랐다. 주제가 같아도 감정은 다를 수 있다. BoW는 어순을 바꿔도 단어 빈도가 같으면 같은 벡터를 만든다. 또한 `charge`가 충전과 요금을 뜻할 때 같은 열을 쓰고, 비슷한 뜻의 `great`와 `excellent`는 서로 다른 열을 쓴다.

다음 실험에서는 축약형을 먼저 풀고 연속된 단어 쌍을 추가해 부정 표현의 오류를 비교할 수 있다. 미등록 단어에는 문자 단위 n-gram을, 다의어와 동의어에는 문맥 임베딩을 각각 적용해 같은 분할에서 Macro F1과 오류 유형별 변화량을 확인할 수 있다.
