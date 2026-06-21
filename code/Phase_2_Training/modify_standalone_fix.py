import nbformat

nb_path = r'c:\Users\Moon\Desktop\DL_Project\code\Phase_2_Training\Standalone_Evaluation.ipynb'

try:
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)
        
    for cell in nb.cells:
        if "5. 정량적 성능 지표 출력" in cell.source:
            new_source = """# ==========================================
# 5. 정량적 성능 지표 출력 (수동 임계값 적용)
# ==========================================
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc, precision_recall_curve, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.manifold import TSNE

y_true = labels  

# 💡 실제 서비스처럼 임계값을 수동으로 직접 설정하세요! (예: 0.9793)
MANUAL_THRESHOLD = 0.9793

print(f"🔹 설정된 수동 임계값 (Threshold) : {MANUAL_THRESHOLD:.4f}")
print("   -> 유사도가 이 값보다 낮으면 '음주(Intoxicated)'로 판정합니다.")

# 유사도가 임계값 미만이면 음주(1), 이상이면 맨정신(0)
y_pred = (sim_to_sober < MANUAL_THRESHOLD).astype(int)

# 성능 지표 계산
acc = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)

y_scores = 1.0 - sim_to_sober # ROC-AUC 계산용 역산 점수
fpr, tpr, roc_thresholds = roc_curve(y_true, y_scores)
roc_auc = auc(fpr, tpr)

print("\\n" + "="*50)
print(f" 🏆 수동 임계값 적용 성적표 ({MODEL_NAME if 'MODEL_NAME' in locals() else 'Model'})")
print("="*50)
print(f"✅ 정확도 (Accuracy)  : {acc * 100:.2f}%")
print(f"🎯 정밀도 (Precision) : {precision * 100:.2f}%")
print(f"🔎 재현율 (Recall)    : {recall * 100:.2f}%")
print(f"⭐ F1-Score         : {f1 * 100:.2f}%")
print(f"📈 ROC-AUC Score    : {roc_auc:.4f}")
print("="*50)

print("\\n[상세 분류 리포트]")
print(classification_report(y_true, y_pred, target_names=["Sober(0)", "Intoxicated(1)"], zero_division=0))

# t-SNE 시각화
n_samples = len(embeddings)
perplexity_value = min(30, max(2, n_samples // 3))
tsne = TSNE(n_components=2, perplexity=perplexity_value, random_state=42)
emb_2d = tsne.fit_transform(embeddings)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.scatterplot(x=emb_2d[:, 0], y=emb_2d[:, 1], hue=['Sober(0)' if l == 0 else 'Intoxicated(1)' for l in labels], palette=['blue', 'red'], s=100, alpha=0.8)
plt.title("t-SNE of Test Embeddings")
plt.xlabel("Dim 1")
plt.ylabel("Dim 2")

plt.subplot(1, 2, 2)
sns.histplot(data=pd.DataFrame({'Label': ['Sober(0)' if l == 0 else 'Intoxicated(1)' for l in labels], 'Sim': sim_to_sober}), x='Sim', hue='Label', kde=False, bins=20)
plt.axvline(x=MANUAL_THRESHOLD, color='r', linestyle='--', label=f'Threshold ({MANUAL_THRESHOLD})')
plt.title("Cosine Similarity Histogram")
plt.xlabel("Similarity (1.0 = Perfect Sober)")
plt.legend()
plt.tight_layout()
plt.show()"""
            cell.source = new_source
            
        elif "6. 오답 노트" in cell.source:
            new_source = """# ==========================================
# 6. 오답 노트 (틀린 파일 확인)
# ==========================================
print("\\n" + "="*50)
print(" 🚨 수동 임계값 기준 오답 노트")
print("="*50)
error_count = 0
for i in range(len(df_test)):
    if y_true[i] != y_pred[i]:
        error_count += 1
        print(f"[{error_count}] 파일: {df_test.iloc[i]['file_path']}")
        print(f"   ▶ 정답: {'Intoxicated(취함)' if y_true[i] == 1 else 'Sober(맨정신)'} | 예측: {'Intoxicated(취함)' if y_pred[i] == 1 else 'Sober(맨정신)'}")
        print(f"   ▶ 유사도 점수: {sim_to_sober[i]:.4f} (기준점: {MANUAL_THRESHOLD:.4f})\\n")

if error_count == 0:
    print("축하합니다! 100% 정답을 맞혔습니다! 🎉")"""
            cell.source = new_source
            
    with open(nb_path, 'w', encoding='utf-8') as f:
        nbformat.write(nb, f)
    print("Modified Standalone_Evaluation.ipynb to fix newline errors.")
except Exception as e:
    print(e)
