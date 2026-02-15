import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix

# Загрузка данных из CSV файла
df = pd.read_csv("/Users/samiraalieva/Desktop/Алиева Самира Мехмановна-3.csv")
# --- Задача 1 ---
#Вопрос 1
# Общее количество записей
total_transactions = len(df)
# Количество мошеннических операций
fraudulent_transactions = df['fraud'].sum()
# Доля мошеннических операций
fraud_ratio = fraudulent_transactions / total_transactions
# Вывод результата с округлением до сотых
print(f"Доля мошеннических операций: {fraud_ratio:.2f}")
# --- Задача 2 ---
# Модель 1:
# y ~ distance_from_home + ratio_to_median_purchase_price + repeat_retailer
X1 = df[['distance_from_home', 'ratio_to_median_purchase_price', 'repeat_retailer']]
y = df['fraud']
# Добавляем константу (свободный член)
X1 = sm.add_constant(X1)
# Обучаем модель
model1 = sm.Logit(y, X1).fit(disp=False)
# Прогнозы модели 1
y_pred_prob_model1 = model1.predict(X1)
# Выводим результат модели
print("\n--- Модель 1 ---")
print(model1.summary())
# Вопрос 2: Коэффициент при переменной distance_from_home
coef_q2 = model1.params['distance_from_home']
print(f"\nВопрос 2: Коэффициент при distance_from_home в Модели 1: {coef_q2:.2f}")
# --- Модель 2 ---
# y ~ distance_from_last_transaction + ratio_to_median_purchase_price + repeat_retailer + used_pin_number
X2 = df[['distance_from_last_transaction', 'ratio_to_median_purchase_price', 'repeat_retailer', 'used_pin_number']]
y = df['fraud']
# Добавляем константу
X2 = sm.add_constant(X2)
# Обучаем модель
model2 = sm.Logit(y, X2).fit(disp=False)
# Прогнозы модели 2
y_pred_prob_model2 = model2.predict(X2)
# Выводим результат модели
print("\n--- Модель 2 ---")
print(model2.summary())
# Вопрос 3: Коэффициент при переменной ratio_to_median_purchase_price
coef_q3 = model2.params['ratio_to_median_purchase_price']
print(f"\nВопрос 3: Коэффициент при ratio_to_median_purchase_price в Модели 2: {coef_q3:.2f}")
# --- Задача 3 ---
# Вычисление ROC кривых и AUC
fpr1, tpr1, _ = roc_curve(y, y_pred_prob_model1)
roc_auc1 = auc(fpr1, tpr1)
fpr2, tpr2, _ = roc_curve(y, y_pred_prob_model2)
roc_auc2 = auc(fpr2, tpr2)
# График ROC-кривых
plt.figure(figsize=(8, 6))
plt.plot(fpr1, tpr1, color='blue',
         lw=2, label=f'Модель 1 (AUC = {roc_auc1:.3f})')
plt.plot(fpr2, tpr2, color='green',
         lw=2, label=f'Модель 2 (AUC = {roc_auc2:.3f})')
# Линия случайного классификатора
plt.plot([0, 1], [0, 1], color='red', linestyle='--', lw=2, label='Случайный (AUC = 0.500)')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC-кривые для Модели 1 и Модели 2')
plt.legend(loc="lower right")
plt.grid(True)
plt.show()
# Вопрос 5: AUC для Модели 1
print(f"\nВопрос 5: AUC для Модели 1: {roc_auc1:.3f}")
# Вопрос 6: AUC для Модели 2
print(f"Вопрос 6: AUC для Модели 2: {roc_auc2:.3f}")
# --- Задача 4 ---
# Выбираем только независимые переменные из Модели 1
X1_median = X1.drop(columns='const').median()
print("\nВопрос 7: Характеристики медианной транзакции:")
print(X1_median)
#Вопрос 8: Статистически значимые переменные ---
print("\nВопрос 8: Статистически значимые переменные в Модели 1 (p < 0.05):")
# Получаем таблицу параметров
summary_df = model1.summary2().tables[1]
# Фильтруем переменные с p-value < 0.05, исключая константу
significant_vars = summary_df.loc[summary_df['P>|z|'] < 0.05].index
significant_vars = significant_vars.drop('const', errors='ignore')
# Выводим список значимых переменных
for var in significant_vars:
    print(f"- {var}")
#Вопрос 9: Предельный эффект ratio_to_median_purchase_price ---
# Получаем параметры модели 1
params = model1.params
# Медианные значения независимых переменных (из вопроса 7)
median_values = X1[['distance_from_home', 'ratio_to_median_purchase_price', 'repeat_retailer']].median()
# Создаем вектор с константой (const) и медианными значениями
X_median = np.array([1] + list(median_values))  # [const, distance_from_home, ratio..., repeat...
# Линейный прогноз (log odds)
xb = np.dot(X_median, params)
# Плотность логистического распределения в точке xb
f_xb = np.exp(-xb) / (1 + np.exp(-xb))**2
# Предельный эффект для переменной ratio_to_median_purchase_price
var_name = 'ratio_to_median_purchase_price'
me_ratio = params[var_name] * f_xb
# Вывод результата
print(f"\nВопрос 9: Предельный эффект при переменной '{var_name}': {me_ratio:.4f}")
# Интерпретация
print(f"""
Интерпретация:
Если отношение объема транзакции к медианной сумме покупок увеличивается на 1 единицу, 
то вероятность мошеннической операции изменяется на примерно {me_ratio:.4f} (то есть на {me_ratio*100:.2f}%),
при прочих равных условиях.
""")
#Вопрос 10: Предельный эффект бинарной переменной 'repeat_retailer' ---
# Используем медианные значения всех переменных, кроме repeat_retailer
median_values_base = X1[['distance_from_home', 'ratio_to_median_purchase_price']].median()
# Создаем два набора данных:
# 1. repeat_retailer = 1
X_with_repeat = np.array([1, median_values_base['distance_from_home'],
                          median_values_base['ratio_to_median_purchase_price'], 1])
# 2. repeat_retailer = 0
X_without_repeat = np.array([1, median_values_base['distance_from_home'],
                             median_values_base['ratio_to_median_purchase_price'], 0])
# Вычисляем линейные прогнозы
xb_with_repeat = np.dot(X_with_repeat, params)
xb_without_repeat = np.dot(X_without_repeat, params)
# Преобразуем в вероятности (логистическая функция)
prob_with_repeat = 1 / (1 + np.exp(-xb_with_repeat))
prob_without_repeat = 1 / (1 + np.exp(-xb_without_repeat))
# Предельный эффект = разница вероятностей
me_binary = prob_with_repeat - prob_without_repeat
# Вывод результата
print(f"\nВопрос 10: Предельный эффект при бинарной переменной 'repeat_retailer': {me_binary:.4f}")
# Интерпретация
print(f"""
Интерпретация:
Если клиент совершал покупки у этого продавца ранее (repeat_retailer = 1), 
то вероятность мошеннической операции изменяется на примерно {me_binary:.4f} (то есть на {me_binary*100:.2f}%),
по сравнению с тем, когда таких покупок не было (repeat_retailer = 0), при прочих равных условиях.
""")
# --- Задача 5: Классификация с порогом 0.5 ---
# Используем модель 1 для классификации
# Получаем предсказанные вероятности
y_pred_prob = model1.predict(X1)
# Применяем порог 0.5 для перевода вероятностей в классы (0 или 1)
y_pred_class = (y_pred_prob >= 0.5).astype(int)
# Реальные значения
y_true = y.values
# Рассчитываем метрики:
# Точность (Accuracy)
acc = accuracy_score(y_true, y_pred_class)
# Чувствительность (Sensitivity / Recall) — доля правильно обнаруженных мошеннических операций
sens = recall_score(y_true, y_pred_class, pos_label=1)
# Специфичность — доля правильно обнаруженных честных операций
tn, fp, fn, tp = confusion_matrix(y_true, y_pred_class).ravel()
spec = tn / (tn + fp)
# Вывод результатов
print(f"\nВопрос 11: Точность (Accuracy) модели при пороге 0.5: {acc:.2f}")
print(f"Вопрос 12: Чувствительность (Sensitivity) модели: {sens:.2f}")
print(f"Вопрос 13: Специфичность (Specificity) модели: {spec:.2f}")
# --- Задача 6: Изменение порогового значения ---
# Новое пороговое значение
new_threshold = 0.3
# Применяем новый порог для перевода вероятностей в классы
y_pred_class_new = (y_pred_prob >= new_threshold).astype(int)
# Вычисляем метрики с новым порогом
acc_new = accuracy_score(y_true, y_pred_class_new)
sens_new = recall_score(y_true, y_pred_class_new, pos_label=1)
# Специфичность с новым порогом
tn_new, fp_new, fn_new, tp_new = confusion_matrix(y_true, y_pred_class_new).ravel()
spec_new = tn_new / (tn_new + fp_new)
# Вывод результатов
print(f"\nВопрос 14: Новое пороговое значение: {new_threshold:.2f}")
print("Комментарий: Порог снижен до 0.3, так как доля мошеннических операций мала (~9%), и важно лучше выявлять аномалии.")
print(f"Вопрос 15: Точность (Accuracy) модели при пороге {new_threshold}: {acc_new:.2f}")
print(f"Вопрос 16: Чувствительность (Sensitivity) модели: {sens_new:.2f}")
print(f"Вопрос 17: Специфичность (Specificity) модели: {spec_new:.2f}")
# --- Задача 7 ---
# Вопрос 18: Предсказанная вероятность для медианной транзакции
# Получаем параметры модели
params = model1.params
# Медианные значения независимых переменных (уже есть в коде)
median_values = X1[['distance_from_home', 'ratio_to_median_purchase_price', 'repeat_retailer']].median()
# Создаем вектор с константой и медианными значениями
X_median = np.array([1] + list(median_values))  # [const, distance_from_home, ratio..., repeat...]
# Линейный прогноз (log odds)
xb = np.dot(X_median, params)
# Преобразуем log odds в вероятность (логистическая функция)
predicted_prob = 1 / (1 + np.exp(-xb))
# Выводим результат
print(f"\nВопрос 18: Предсказанная вероятность мошенничества для медианной транзакции: {predicted_prob:.4f}")
# --- Вопрос 19: Классификация при пороге 0.5 ---
threshold = 0.5
predicted_class = 1 if predicted_prob >= threshold else 0
print(f"Вопрос 19: Транзакция будет отнесена к классу {predicted_class} (0 – обычная, 1 – мошенническая)")


