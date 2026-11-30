from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip()))

md('''# GRU 기반 항공기 엔진 잔여수명 예측 — FD001 데이터 탐색과 전처리

이 노트북은 **설명 → 코드 → 실제 실행 결과** 순서로 데이터를 탐색하고, 기본 GRU와 제안 GRU에 공통으로 사용할 입력을 준비합니다. 모델 학습과 성능 평가는 다음 단계입니다.

* 원본: `CMAPSSData/train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`
* 데이터 설명: 같은 폴더의 `readme.txt`, [NASA 공식 안내](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)
* FD001: 학습 100대, 테스트 100대, 단일 운전 조건, HPC 열화 고장 모드의 시뮬레이션.
* 최근 30사이클 센서 기록 → 마지막 시점의 RUL(남은 운전 사이클 수). RUL 상한은 적용하지 않습니다.

참고 노트북은 설명·탐색 구성만 참고했습니다. 부동산 분류용 인코딩이나 결측 대체를 그대로 적용하지 않고, 엔진 시계열에 맞게 처리합니다. 공식 테스트 정답은 센서 선택·스케일러 적합에 사용하지 않습니다.''')
md('''## 1. 라이브러리와 재현 설정
분할 시드 42, 검증 비율 20%, 입력 길이 30을 고정합니다. 그래프의 한글은 Windows의 맑은 고딕을 사용합니다. `processed_fd001`에 결과를 저장합니다. 노트북은 현재 폴더 또는 그 상위에서 `CMAPSSData`를 찾으므로, 노트북 폴더에서 실행하세요.''')
code('''from pathlib import Path
import sys, json, hashlib, platform
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display, Markdown
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import sklearn

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'CMAPSSData').is_dir())
DATA = ROOT/'CMAPSSData'
OUT = ROOT/'processed_fd001'
OUT.mkdir(exist_ok=True)
SEED, WINDOW = 42, 30
np.random.seed(SEED)
sns.set_theme(style='whitegrid')
plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False,
                     'figure.dpi': 110, 'figure.figsize': (10, 4)})
pd.set_option('display.max_columns', 30)
def showfig(name):
    plt.tight_layout()
    plt.savefig(OUT/f'{name}.png', dpi=150, bbox_inches='tight')
    plt.show()
print('Python:', platform.python_version(), '| pandas:', pd.__version__, '| sklearn:', sklearn.__version__)
print('저장 폴더:', OUT)''')
md('''## 2. 원본 읽기와 변수 구성
원본은 헤더가 없는 공백 구분 텍스트입니다. `sep=r"\\s+"`로 여러 공백을 하나의 구분자로 처리합니다. 엔진 ID 1개, 사이클 1개, 운전 설정 3개, 센서 21개로 **총 26열**입니다. 로컬 readme 마지막 센서 번호의 오기는 실제 열 수(26열)와 앞의 정의로 확인합니다. `RUL_FD001.txt`의 각 행은 테스트 엔진 번호 순서에 대응합니다.''')
code('''sensors = [f'sensor_{i:02d}' for i in range(1, 22)]
settings = [f'setting_{i}' for i in range(1, 4)]
columns = ['engine_id', 'cycle'] + settings + sensors
def read_raw(name):
    frame = pd.read_csv(DATA/name, sep=r'\\s+', header=None)
    assert frame.shape[1] == 26, f'{name}: 예상과 다른 열 개수'
    frame.columns = columns
    assert np.isfinite(frame.to_numpy()).all()
    for c in ['engine_id', 'cycle']:
        assert frame[c].eq(frame[c].astype(int)).all()
        frame[c] = frame[c].astype(int)
    return frame.sort_values(['engine_id','cycle']).reset_index(drop=True)
raw = read_raw('train_FD001.txt')
test = read_raw('test_FD001.txt')
truth = pd.read_csv(DATA/'RUL_FD001.txt', sep=r'\\s+', header=None)
assert truth.shape == (test.engine_id.nunique(), 1)
assert np.isfinite(truth.to_numpy()).all() and (truth.to_numpy() >= 0).all()
labels = pd.DataFrame({'engine_id': sorted(test.engine_id.unique()), 'RUL': truth[0].to_numpy()})
dictionary = pd.DataFrame([
    ['engine_id', '정수', '엔진 구분 및 분할', '입력 제외'],
    ['cycle', '정수 / 사이클', '시간 순서와 RUL 계산', '입력 제외'],
    ['setting_1~3', '실수', '운전 조건', '주 실험 입력 제외'],
    ['sensor_01~21', '실수', '센서 측정값; 단위는 센서마다 다름', '상수 센서 제외 후 입력'],
    ['RUL', '사이클', '고장까지 남은 사이클 수', '회귀 정답']
], columns=['변수','자료형/단위','역할','처리'])
display(dictionary)
display(pd.DataFrame({'데이터':['공식 학습','공식 테스트','테스트 정답'],
                      '행 수':[len(raw),len(test),len(labels)], '열 수':[raw.shape[1],test.shape[1],2]}))
display(raw.head(), test.head(), labels.head())
raw.info()''')
md('''## 3. 데이터 품질 점검
결측·무한값, 엔진과 사이클의 중복, 사이클 누락을 확인합니다. 센서값만 같은 행은 서로 다른 엔진·시점에서 나타날 수 있으므로 중복 제거하지 않습니다. 사이클이 연속이어야 30행이 최근 30사이클을 뜻합니다. 이상이 발견되면 임의로 채우지 않고 실행을 중단합니다.''')
code('''quality = []
for name, df in [('공식 학습',raw),('공식 테스트',test)]:
    gaps = sum(not np.array_equal(g.cycle.to_numpy(), np.arange(1,len(g)+1))
               for _,g in df.groupby('engine_id'))
    quality.append([name,df.engine_id.nunique(),int(df.isna().sum().sum()),
                    int(df.duplicated(['engine_id','cycle']).sum()),gaps])
quality = pd.DataFrame(quality, columns=['데이터','엔진 수','결측 수','중복 키 수','비연속 엔진 수'])
display(quality)
assert (quality[['결측 수','중복 키 수','비연속 엔진 수']] == 0).all().all()
assert raw.engine_id.nunique() == test.engine_id.nunique() == 100
print('품질 점검 통과: 결측 대체나 행 삭제가 필요하지 않습니다.')''')
md('''## 4. 엔진 단위 학습·검증 분할과 RUL 계산
공식 학습 엔진 100대를 80대/20대로 나눕니다. 겹치는 입력 구간이 양쪽에 섞이지 않도록 **윈도 생성 이전에 엔진을 분리**합니다. 각 학습 엔진의 RUL은 `마지막 사이클 - 현재 사이클`이며 마지막 행의 RUL은 0입니다. 테스트의 마지막 사이클은 고장 시점이 아니므로 이 공식을 테스트에 적용하지 않습니다.

이후 센서 분포와 상관관계 등 전처리 판단을 위한 EDA는 학습용 80대만 사용합니다. 테스트는 구조·입력 길이 확인만 수행합니다.''')
code('''ids_train, ids_valid = train_test_split(sorted(raw.engine_id.unique()), test_size=0.2, random_state=SEED)
raw['RUL'] = raw.groupby('engine_id').cycle.transform('max') - raw.cycle
train = raw[raw.engine_id.isin(ids_train)].copy()
valid = raw[raw.engine_id.isin(ids_valid)].copy()
assert set(ids_train).isdisjoint(ids_valid)
assert raw.groupby('engine_id').tail(1).RUL.eq(0).all()
split_table = pd.DataFrame({'engine_id': sorted(raw.engine_id.unique())})
split_table['split'] = np.where(split_table.engine_id.isin(ids_train), 'train', 'valid')
display(pd.DataFrame({'구분':['학습','검증','테스트'], '엔진 수':[len(ids_train),len(ids_valid),100],
                      '행 수':[len(train),len(valid),len(test)]}))
display(train[['engine_id','cycle','RUL']].head())
print('학습 엔진:', sorted(ids_train))
print('검증 엔진:', sorted(ids_valid))''')
md('''## 5. EDA — 엔진 수명과 RUL 분포
왼쪽은 학습용 엔진별 전체 수명, 오른쪽은 학습용 각 행의 RUL 분포입니다. 행 단위 분포는 긴 수명의 엔진이 더 많이 기여합니다. 윈도 학습도 같은 구조이므로 엔진별 균등한 기여를 가정하면 안 됩니다. RUL을 임의 상한으로 자르지 않습니다.''')
code('''life = train.groupby('engine_id').cycle.max()
display(life.describe().to_frame('학습 엔진 수명'), train.RUL.describe().to_frame('학습 행 RUL'))
fig, axes = plt.subplots(1,2,figsize=(12,4))
sns.histplot(life,bins=15,ax=axes[0]); axes[0].set(title='학습 엔진 전체 수명 분포',xlabel='수명 (사이클)',ylabel='엔진 수')
sns.histplot(train.RUL,bins=30,ax=axes[1]); axes[1].set(title='학습 행의 RUL 분포',xlabel='RUL (사이클)',ylabel='행 수')
showfig('01_lifetime_rul')
display(Markdown(f'**실행 결과:** 학습 엔진 수명은 {life.min()}~{life.max()}사이클, 중앙값은 {life.median():.1f}사이클입니다. 학습 행의 RUL 범위는 {train.RUL.min()}~{train.RUL.max()}사이클입니다.'))''')
md('''## 6. EDA — 센서 통계와 상수 변수
각 센서의 최소·최대·평균·표준편차와 고유값 수를 확인합니다. 상수 여부는 부동소수점 분산의 반올림에 의존하지 않고 **학습 데이터의 고유값이 1개인지**로 판별합니다. 작은 변화가 있는 센서는 임의로 제거하지 않습니다. 센서별 단위와 스케일이 다르므로 원본 표준편차는 로그 축으로 비교합니다.''')
code('''stats = train[sensors].describe().T
stats['nunique'] = train[sensors].nunique()
drop_sensors = stats.index[stats['nunique'].eq(1)].tolist()
features = [c for c in sensors if c not in drop_sensors]
display(stats)
display(train[settings].describe().T)
print('제외 센서:', drop_sensors)
print('사용 센서:', features, '| 개수:', len(features))
fig, ax = plt.subplots(figsize=(11,4))
stats.loc[features,'std'].plot.bar(ax=ax,logy=True,color='#247a9b')
ax.set(title='변화가 있는 센서의 원본 표준편차',ylabel='표준편차 (로그 축)',xlabel='센서')
showfig('02_sensor_std')
display(Markdown(f'**실행 결과:** 상수 센서 {len(drop_sensors)}개를 제외하여 {len(features)}개 센서를 모델 입력으로 유지합니다. 운전 설정값은 확인용이며 주 실험 입력에 포함하지 않습니다.'))''')
md('''## 7. EDA — 센서 추이와 분포
학습 엔진 중 번호가 작은 3대의 센서 추이를 비교합니다. 각 선은 하나의 엔진이며, 다른 엔진을 이어 붙이지 않습니다. 센서 측정에는 노이즈가 있으므로 개별 시점의 값만으로 고장을 판단할 수 없습니다. 대표 센서의 분포를 함께 보고 특이값을 확인하되, 극단값이 열화 신호일 수 있어 자동 삭제하거나 클리핑하지 않습니다.''')
code('''example_ids = sorted(ids_train)[:3]
representatives = ['sensor_02','sensor_07','sensor_11','sensor_15']
fig, axes = plt.subplots(2,2,figsize=(12,7))
for ax, sensor in zip(axes.flat,representatives):
    for eid in example_ids:
        g = train[train.engine_id.eq(eid)]
        ax.plot(g.cycle,g[sensor],label=f'엔진 {eid}',alpha=.8)
    ax.set(title=sensor,xlabel='운전 사이클',ylabel='원본 센서값'); ax.legend()
showfig('03_sensor_trends')
fig, axes = plt.subplots(2,2,figsize=(12,7))
for ax,sensor in zip(axes.flat,representatives):
    sns.histplot(train[sensor],bins=35,ax=ax)
    ax.set(title=sensor,xlabel='원본 센서값',ylabel='행 수')
showfig('04_sensor_distributions')
print('그래프는 학습 엔진만 사용하며 평활화·이상치 삭제를 적용하지 않았습니다.')''')
md('''## 8. EDA — 상관관계
학습 데이터에서 센서 간 Pearson 상관계수와 RUL과의 상관계수를 확인합니다. 동일 엔진의 반복 측정이 포함되어 있으므로 상관계수를 인과관계나 독립 표본의 통계 검정으로 해석하지 않습니다. 상관이 높다고 GRU 입력을 임의 제거하지 않으며, 두 모델에는 같은 센서 목록을 사용합니다.''')
code('''corr = train[features+['RUL']].corr()
fig, ax = plt.subplots(figsize=(12,10))
sns.heatmap(corr, cmap='coolwarm',center=0,vmin=-1,vmax=1,annot=True,fmt='.2f',ax=ax,annot_kws={'fontsize':7})
ax.set_title('학습 센서 및 RUL 상관관계')
showfig('05_correlation')
rul_corr = corr['RUL'].drop('RUL').sort_values()
fig, ax = plt.subplots(figsize=(10,5))
rul_corr.plot.barh(ax=ax,color=['#cb6565' if x<0 else '#247a9b' for x in rul_corr])
ax.set(xlabel='Pearson 상관계수',title='센서와 RUL의 선형 상관관계',xlim=(-1,1))
showfig('06_rul_correlation')
display(rul_corr.to_frame('RUL 상관계수'))
display(Markdown(f'**실행 결과:** 절댓값 기준 RUL과의 상관이 가장 큰 센서는 `{rul_corr.abs().idxmax()}`입니다. 이 결과만으로 예측 성능이나 센서 중요도를 확정하지 않습니다.'))''')
md('''## 9. 전처리 — 학습 기준 표준화
`StandardScaler`로 각 센서를 `(값 - 학습 평균) / 학습 표준편차`로 변환합니다. 학습 80대의 모든 행에만 적합하고 검증·테스트에는 동일한 변환을 적용합니다. 스케일러 표준편차는 `ddof=0`입니다. ID, 사이클, RUL은 표준화하지 않습니다. 검증·테스트 평균이 0이 아니어도 오류가 아닙니다.''')
code('''scaler = StandardScaler().fit(train[features])
def transform(df, target=True):
    result = df[['engine_id','cycle']].copy()
    result[features] = scaler.transform(df[features])
    if target: result['RUL'] = df.RUL.to_numpy()
    return result
train_p, valid_p, test_p = transform(train), transform(valid), transform(test,False)
scaler_table = pd.DataFrame({'sensor':features,'mean':scaler.mean_,'scale':scaler.scale_})
display(scaler_table, train_p.head())
check_scale = pd.DataFrame({'평균':train_p[features].mean(),'표준편차_ddof0':train_p[features].std(ddof=0)})
display(check_scale)
assert np.allclose(check_scale['평균'],0,atol=1e-9)
assert np.allclose(check_scale['표준편차_ddof0'],1)
fig, axes = plt.subplots(1,2,figsize=(13,4))
sns.boxplot(data=train[representatives],ax=axes[0]); axes[0].set_title('원본: 센서별 단위 차이')
sns.boxplot(data=train_p[representatives],ax=axes[1]); axes[1].set_title('표준화 후: 학습 기준 동일 스케일')
showfig('07_scaling')''')
md('''## 10. 30사이클 입력 생성
학습·검증은 엔진별로 한 행씩 이동하며 `[시작 사이클, 끝 사이클]`의 센서를 쌓습니다. 정답은 **끝 사이클의 RUL**입니다. 엔진 수명이 N이면 입력은 `N-30+1`개입니다. 테스트는 엔진별 마지막 30행만 사용하며 정답 파일과 엔진 ID로 대응합니다.

30사이클보다 짧은 엔진이 있으면 임의로 패딩하거나 제외하지 않고 중단합니다. `X` 축 순서는 `(입력 개수, 30시점, 센서 수)`이며 센서 순서는 앞서 정한 `features`와 같습니다.''')
code('''lengths = test.groupby('engine_id').size()
display(lengths.describe().to_frame('테스트 관측 길이'))
assert lengths.ge(WINDOW).all(), '30사이클 미만 엔진: 별도 정책 필요'
def make_windows(frame, last_only=False):
    xs, ys, meta = [], [], []
    for eid,g in frame.groupby('engine_id',sort=True):
        g = g.sort_values('cycle')
        assert len(g) >= WINDOW
        values = g[features].to_numpy(dtype=np.float32)
        ends = [len(g)-1] if last_only else range(WINDOW-1,len(g))
        for end in ends:
            xs.append(values[end-WINDOW+1:end+1])
            meta.append([int(eid),int(g.iloc[end-WINDOW+1].cycle),int(g.iloc[end].cycle)])
            if not last_only: ys.append(float(g.iloc[end].RUL))
    return np.stack(xs),np.asarray(ys,dtype=np.float32),pd.DataFrame(meta,columns=['engine_id','start_cycle','end_cycle'])
X_train,y_train,meta_train = make_windows(train_p)
X_valid,y_valid,meta_valid = make_windows(valid_p)
X_test,_,meta_test = make_windows(test_p,True)
meta_test = meta_test.merge(labels,on='engine_id',how='left',validate='one_to_one')
y_test = meta_test.RUL.to_numpy(dtype=np.float32)
meta_train['RUL'], meta_valid['RUL'] = y_train, y_valid
summary = pd.DataFrame({'구분':['train','valid','test'], 'X shape':[str(x.shape) for x in [X_train,X_valid,X_test]],
                        'y shape':[str(y.shape) for y in [y_train,y_valid,y_test]]})
display(summary, meta_train.head(),meta_test.head())
assert len(X_test) == 100 and meta_test.engine_id.nunique() == 100
print(f'테스트 {len(lengths)}대 모두 길이 {WINDOW} 충족. 최소 관측 길이: {lengths.min()}')''')
md('''## 11. 입력과 정답의 대응 검증
첫 학습 윈도의 센서값·사이클·RUL을 원본과 대조하고, 모든 입력의 유한값과 예상 개수를 확인합니다. 이 검증은 다른 엔진을 섞거나 정답을 한 시점 밀리는 오류를 방지합니다. 테스트 RUL은 정답 전용이며 `X_test`에는 포함되지 않습니다.''')
code('''first = meta_train.iloc[0]
source = train_p[(train_p.engine_id == first.engine_id) & train_p.cycle.between(first.start_cycle,first.end_cycle)]
assert np.allclose(X_train[0],source[features].to_numpy())
assert y_train[0] == source.RUL.iloc[-1]
for frame,x,y in [(train_p,X_train,y_train),(valid_p,X_valid,y_valid)]:
    expected = int((frame.groupby('engine_id').size()-WINDOW+1).sum())
    assert len(x) == expected == len(y)
for x in [X_train,X_valid,X_test]:
    assert x.shape[1:] == (WINDOW,len(features)) and np.isfinite(x).all()
assert np.array_equal(meta_test.engine_id,labels.engine_id)
assert np.array_equal(y_test,labels.RUL.to_numpy())
display(source[['engine_id','cycle','RUL']].iloc[[0,-1]])
print(f'첫 입력: 엔진 {int(first.engine_id)}, {int(first.start_cycle)}~{int(first.end_cycle)}사이클 → RUL {y_train[0]:.0f}')
print('엔진 분리, 입력 개수, 축 크기, 정답 대응 및 유한값 검증 통과')''')
md('''## 12. CSV·GRU 배열·전처리 설정 저장
CSV는 한 행이 엔진의 한 사이클인 형태로 저장합니다. `engine_id`, `cycle`은 윈도 재구성용이고 **모델 입력은 센서 열만**입니다. 테스트 CSV에는 정답을 합치지 않고 별도 파일로 저장합니다.

CSV는 3차원 축을 직접 표현할 수 없으므로 실제 GRU 학습용 배열도 `gru_sequences.npz`에 함께 저장합니다. 윈도별 엔진·시작·끝·정답 대응은 메타데이터 CSV로 제공합니다. `preprocessing_config.json`과 `scaler_parameters.csv`를 사용하면 동일한 센서 순서와 표준화로 재현할 수 있습니다. 원본 SHA-256도 기록합니다.''')
code('''def save_csv(df,name): df.to_csv(OUT/name,index=False,encoding='utf-8-sig')
for df,name in [(train_p,'train_preprocessed.csv'),(valid_p,'valid_preprocessed.csv'),
                (test_p,'test_preprocessed.csv'),(labels,'test_labels.csv'),
                (split_table,'engine_split.csv'),(scaler_table,'scaler_parameters.csv'),
                (meta_train,'train_windows.csv'),(meta_valid,'valid_windows.csv'),(meta_test,'test_windows.csv'),
                (dictionary,'data_dictionary.csv'),(stats.rename_axis('sensor').reset_index(),'sensor_statistics_train.csv')]:
    save_csv(df,name)
np.savez_compressed(OUT/'gru_sequences.npz',X_train=X_train,y_train=y_train,
                    X_valid=X_valid,y_valid=y_valid,X_test=X_test,y_test=y_test)
config = {'seed':SEED,'validation_fraction':0.2,'window_length':WINDOW,'rul_cap':None,
          'features':features,'removed_constant_sensors':drop_sensors,'model_excluded_columns':['engine_id','cycle',*settings,'RUL'],
          'train_engines':sorted(map(int,ids_train)),'valid_engines':sorted(map(int,ids_valid)),
          'standardization':'StandardScaler, training engines only, ddof=0',
          'test_evaluation_engines':len(X_test),'short_test_policy':'assert length >= 30; no padding or exclusion',
          'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__},
          'source_sha256':{name:hashlib.sha256((DATA/name).read_bytes()).hexdigest()
                           for name in ['train_FD001.txt','test_FD001.txt','RUL_FD001.txt']}}
(OUT/'preprocessing_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
# 저장 파일을 다시 읽어 행 수·열 순서와 배열을 검증합니다.
for df,name in [(train_p,'train_preprocessed.csv'),(valid_p,'valid_preprocessed.csv'),(test_p,'test_preprocessed.csv')]:
    loaded = pd.read_csv(OUT/name)
    assert loaded.shape == df.shape and loaded.columns.tolist() == df.columns.tolist()
    assert np.allclose(loaded.to_numpy(),df.to_numpy())
with np.load(OUT/'gru_sequences.npz') as z:
    assert np.array_equal(z['X_train'],X_train) and np.array_equal(z['y_test'],y_test)
display(pd.DataFrame([{'파일':p.name,'크기_KB':round(p.stat().st_size/1024,1)} for p in sorted(OUT.iterdir()) if p.is_file()]))
print('저장 후 다시 읽기 검증 통과')''')
md('''## 13. 결과 해석과 다음 단계
위 표와 그래프는 실제 원본을 실행해 얻은 결과입니다. 상수 센서만 제외하고, 결측 대체·이상치 삭제·RUL 상한·추가 파생 센서는 사용하지 않았습니다. 학습과 검증의 엔진을 분리하고 학습 통계로만 표준화했습니다.

다음 단계에서는 같은 `X_train`, `X_valid`, `X_test`로 기본 GRU(마지막 은닉 상태)와 제안 GRU(마지막+평균 은닉 상태)를 비교하세요. 손실·옵티마이저·배치 크기·조기 종료와 반복 시드 세트를 통일하고, 테스트는 설정 확정 후 평가합니다. MAE, RMSE, 과대예측 비율과 과대예측 건의 평균 오차를 기록하며 짧은 실제 RUL 구간의 기준도 테스트 결과를 보기 전에 정하세요.

**주의:** 이 노트북은 전처리까지 수행하며 모델 성능 수치는 생성하지 않습니다. 남은 사이클 수는 날짜가 아니고, 시뮬레이션 FD001의 결과를 실제 엔진 정비 일정에 바로 적용할 수 없습니다.''')
nb = nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.13'}})
path = ROOT/'FD001_EDA_전처리.ipynb'
nbf.write(nb,path)
print(path)
