
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = Path(__file__).with_name("vgchartz-2024.csv")


sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.figsize"] = (11, 6)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 11


df = pd.read_csv(DATA_PATH)
print("Размерность датасета (строки, столбцы):", df.shape)
print("\n Первые 10 строк датасета:")
print(df.head(10).to_string(index=False))
print("\n Типы данных и пропуски:")
print(df.info())


df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
num_cols = ["critic_score", "total_sales", "na_sales", "jp_sales", "pal_sales", "other_sales"]
for col in num_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")


temporal = df.dropna(subset=["release_date", "total_sales"]).copy()
temporal["release_year"] = temporal["release_date"].dt.year
year_sales = temporal.groupby("release_year")["total_sales"].sum().sort_index()
if not year_sales.empty:
    plt.figure()
    plt.plot(year_sales.index, year_sales.values, marker="o", linewidth=1.8)
    plt.title("Суммарные глобальные продажи игр по году выпуска")
    plt.xlabel("Год выпуска")
    plt.ylabel("Продажи, млн копий")
    plt.tight_layout()
    plt.show()
else:
    print("Недостаточно записей с датой выпуска и известными продажами для линейного графика.")


scatter_time = temporal.sample(min(1500, len(temporal)), random_state=42) if len(temporal) else temporal
if not scatter_time.empty:
    plt.figure()
    plt.scatter(scatter_time["release_year"], scatter_time["total_sales"], alpha=0.35, s=22)
    plt.title("Дополнительный график: продажи отдельных игр по году выпуска")
    plt.xlabel("Год выпуска")
    plt.ylabel("Глобальные продажи, млн копий")
    plt.tight_layout()
    plt.show()
print("Дополнительный график показывает каждую игру отдельной точкой: по оси X — год, по Y — продажи. Он позволяет увидеть разброс и отдельные хиты, которые теряются в годовых суммах; для читаемости показана воспроизводимая выборка до 1500 игр.")


genre_counts = df["genre"].fillna("Нет данных").value_counts()
top_genres = genre_counts.head(5)
other_count = int(genre_counts.iloc[5:].sum())
pie_data = top_genres.copy()
if other_count > 0:
    pie_data.loc["Другие жанры"] = other_count
plt.figure(figsize=(8, 8))
plt.pie(pie_data.values, labels=pie_data.index, autopct="%1.1f%%", startangle=90, counterclock=False)
plt.title("Состав датасета по жанрам топ-5 и остальные")
plt.tight_layout()
plt.show()
print("На круговой диаграмме показаны доли числа игр по жанрам; редкие жанры объединены в «Другие», чтобы сохранить читаемость.")


genre_sales = df.dropna(subset=["total_sales"]).groupby("genre")["total_sales"].sum().sort_values(ascending=False)

plot_genres = genre_sales.head(10)
plt.figure()
plt.bar(plot_genres.index.astype(str), plot_genres.values, color=sns.color_palette("deep", len(plot_genres)))
plt.title("Топ-10 жанров по суммарным глобальным продажам вертикально")
plt.xlabel("Жанр")
plt.ylabel("Продажи, млн копий")
plt.xticks(rotation=40, ha="right")
plt.tight_layout()
plt.show()

plt.figure()
plt.barh(plot_genres.index.astype(str)[::-1], plot_genres.values[::-1], color=sns.color_palette("deep", len(plot_genres)))
plt.title("Топ-10 жанров по суммарным глобальным продажам горизонтально")
plt.xlabel("Продажи, млн копий")
plt.ylabel("Жанр")
plt.tight_layout()
plt.show()


regions = ["na_sales", "jp_sales", "pal_sales", "other_sales"]
regional = df.dropna(subset=["genre"])[["genre"] + regions].groupby("genre").sum(min_count=1)
top6 = genre_sales.head(6).index
regional_top = regional.reindex(top6).fillna(0)
ax = regional_top.plot(kind="bar", figsize=(12, 6), width=0.82)
ax.set_title("Продажи по регионам для 6 ведущих жанров")
ax.set_xlabel("Жанр")
ax.set_ylabel("Продажи, млн копий")
ax.legend(["Северная Америка", "Япония", "Европа и Африка", "Другие регионы"], title="Регион")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.show()


ax = regional_top.iloc[::-1].plot(kind="barh", stacked=True, figsize=(11, 6),
    color=["#4472C4", "#ED7D31", "#70AD47", "#A5A5A5"])
ax.set_title("Суммарные продажи по регионам: структура продаж топ-6 жанров")
ax.set_xlabel("Продажи, млн копий")
ax.set_ylabel("Жанр")
ax.legend(["Северная Америка", "Япония", "Европа и Африка", "Другие регионы"], title="Регион", loc="lower right")
plt.tight_layout()
plt.show()
print("Накопление уместно: региональные продажи являются частями общего объёма продаж игры/жанра и показывают одновременно итог и его географическую структуру.")


sales = df["total_sales"].dropna()
if not sales.empty:
    upper = sales.quantile(0.99)
    sales_main = sales[sales <= upper]
    plt.figure()
    plt.hist(sales_main, bins=30, edgecolor="white", color="#4472C4")
    plt.title("Распределение глобальных продаж игр до 99-го процентиля")
    plt.xlabel("Глобальные продажи, млн копий")
    plt.ylabel("Число игр")
    plt.tight_layout()
    plt.show()
    print(f"Гистограмма построена по {len(sales_main)} играм; использовано 30 бинов. Такое число показывает форму сильно асимметричного распределения без чрезмерного дробления, а отсечение выше 99-го процентиля делает основную массу видимой. Отсечённый верхний 1% не удаляется из исходного датасета.")
    print("Показатели продаж:", sales.describe().to_dict())


xy = df.dropna(subset=["critic_score", "total_sales"])[["critic_score", "total_sales"]]
if not xy.empty:
    xy_plot = xy.sample(min(5000, len(xy)), random_state=42) if len(xy) > 5000 else xy
    plt.figure()
    plt.scatter(xy_plot["critic_score"], xy_plot["total_sales"], alpha=0.35, s=20)
    plt.title("Связь оценки критиков и глобальных продаж игр")
    plt.xlabel("Оценка критиков из 10")
    plt.ylabel("Глобальные продажи, млн копий")
    plt.tight_layout()
    plt.show()
    pearson = xy["critic_score"].corr(xy["total_sales"], method="pearson")
    spearman = xy["critic_score"].corr(xy["total_sales"], method="spearman")
    print(f"Пар наблюдений: {len(xy)}; корреляция Пирсона: {pearson:.3f}; корреляция Спирмена: {spearman:.3f}.")
    print("Интерпретируйте знак как прямую/обратную связь, а модуль коэффициента — как её силу; точечный график позволяет заметить выбросы. Продажи обычно имеют правостороннюю асимметрию, поэтому редкие хиты могут быть удалены от основной группы.")
else:
    print("Нет строк, где одновременно известны critic_score и total_sales; диаграмму рассеяния построить нельзя.")


if not sales.empty:
    q1, median, q3 = sales.quantile([0.25, 0.5, 0.75])
    iqr = q3 - q1
    lower_fence, upper_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    inliers = sales[(sales >= lower_fence) & (sales <= upper_fence)]
    outliers = sales[(sales < lower_fence) | (sales > upper_fence)]
    whisker_low = inliers.min() if len(inliers) else np.nan
    whisker_high = inliers.max() if len(inliers) else np.nan
    plt.figure()
    plt.boxplot(sales, vert=True, showfliers=True, patch_artist=True,
                boxprops={"facecolor": "#9DC3E6"}, medianprops={"color": "#C00000", "linewidth": 2})
    plt.title("Ящик с усами для глобальных продаж игр")
    plt.ylabel("Глобальные продажи, млн копий")
    plt.xticks([1], ["total_sales"])
    plt.tight_layout()
    plt.show()
    print(f"Медиана={median:.3f} млн копий; Q1={q1:.3f}; Q3={q3:.3f}; IQR={iqr:.3f}.")
    print(f"Границы выбросов по правилу 1.5·IQR: [{lower_fence:.3f}; {upper_fence:.3f}]. Усы: [{whisker_low:.3f}; {whisker_high:.3f}]. Число выбросов: {len(outliers)} из {len(sales)}.")


means = df.dropna(subset=["genre", "total_sales"]).groupby("genre")["total_sales"].mean().sort_values(ascending=False).head(8).sort_values()

fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(means.index, means.values, color="#4472C4", edgecolor="black", linewidth=0.5)
ax.set_title("Средние глобальные продажи по жанрам — Matplotlib")
ax.set_xlabel("Средние продажи одной игры, млн копий")
ax.set_ylabel("Жанр")
ax.grid(axis="x", linestyle="--", alpha=0.4)
fig.tight_layout()
plt.show()

means_df = means.rename("mean_sales").reset_index()
plt.figure(figsize=(10, 5))
sns.barplot(data=means_df, x="mean_sales", y="genre", color="#70AD47", errorbar=None)
plt.title("Средние глобальные продажи по жанрам — Seaborn")
plt.xlabel("Средние продажи одной игры, млн копий")
plt.ylabel("Жанр")
plt.tight_layout()
plt.show()
print("Сравнение: в Matplotlib больше ручного контроля над каждым элементом и удобно строить нестандартные графики; Seaborn требует меньше кода для типовых статистических графиков и хорошо работает с таблицами pandas. Для точного тонкого оформления удобнее Matplotlib, для быстрого сравнения групп — Seaborn.")
print("\nРабота завершена.")
