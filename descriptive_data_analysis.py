# 1. Базовая загрузка и обзор данных


import pandas as pd
import numpy as np

# Загрузка данных
df = pd.read_csv('/home/vlad/projects/sima-land-test-task/dataHR.csv')

# Первый обзор
print("Размер данных:", df.shape)
print("\nПервые 5 строк:")
print(df.head())
print("\nТипы данных:")
print(df.dtypes)




# 2. Проверка пропущенных значений


# Общая информация о пропусках
print("Общее количество пропусков:", df.isnull().sum().sum())
print("\nПропуски по столбцам:")
missing_data = df.isnull().sum()
missing_percent = (df.isnull().sum() / len(df)) * 100
missing_info = pd.DataFrame({
    'Количество пропусков': missing_data,
    'Процент пропусков': missing_percent
})
print(missing_info[missing_info['Количество пропусков'] > 0])



# 3. Проверка дубликатов


# Проверка полных дубликатов строк
duplicates = df.duplicated().sum()
print(f"Полных дубликатов строк: {duplicates}")

# Проверка дубликатов по ключевым столбцам (если есть ID)
if 'id' in df.columns:
    id_duplicates = df['id'].duplicated().sum()
    print(f"Дубликатов ID: {id_duplicates}")




# 4. Проверка аномальных значений


# Статистика для числовых столбцов
numeric_cols = df.select_dtypes(include=[np.number]).columns
if len(numeric_cols) > 0:
    print("\nСтатистика числовых столбцов:")
    print(df[numeric_cols].describe())
    
    # Проверка на выбросы (например, через IQR)
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)].shape[0]
        print(f"{col}: выбросов ~{outliers}")

# Проверка категориальных столбцов
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    print(f"\nУникальные значения в '{col}': {df[col].nunique()}")
    if df[col].nunique() < 20:  # Показываем только если значений немного
        print(f"Частотность:\n{df[col].value_counts()}")



# 5. Проверка конкретных типов ошибок


def check_data_quality(df):
    """Комплексная проверка качества данных"""
    issues = []
    
    # Проверка на отрицательные значения там, где их быть не должно
    for col in numeric_cols:
        if (df[col] < 0).any():
            negative_count = (df[col] < 0).sum()
            issues.append(f"Отрицательные значения в {col}: {negative_count}")
    
    # Проверка на слишком длинные строки в текстовых полях
    text_cols = df.select_dtypes(include=['object']).columns
    for col in text_cols:
        max_len = df[col].str.len().max()
        if max_len > 1000:  # Пример порога
            issues.append(f"Слишком длинные значения в {col}: до {max_len} символов")
    
    # Проверка на странные символы
    for col in text_cols:
        if df[col].str.contains(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]').any():
            issues.append(f"Странные управляющие символы в {col}")
    
    return issues

issues = check_data_quality(df)
if issues:
    print("\nОбнаруженные проблемы:")
    for issue in issues:
        print(f"- {issue}")
else:
    print("\nСерьезных проблем не обнаружено")




# 6. Полный отчет одной функцией


def create_data_quality_report(df, filename=None):
    """Создание полного отчета о качестве данных"""
    report = []
    
    report.append("=" * 50)
    report.append("ОТЧЕТ О КАЧЕСТВЕ ДАННЫХ")
    report.append("=" * 50)
    report.append(f"Всего строк: {len(df)}")
    report.append(f"Всего столбцов: {len(df.columns)}")
    report.append(f"Общее количество пропусков: {df.isnull().sum().sum()}")
    report.append(f"Дубликатов строк: {df.duplicated().sum()}")
    
    # Детали по столбцам
    report.append("\n" + "=" * 50)
    report.append("ДЕТАЛИ ПО СТОЛБЦАМ:")
    report.append("=" * 50)
    
    for col in df.columns:
        report.append(f"\n{col}:")
        report.append(f"  Тип: {df[col].dtype}")
        report.append(f"  Уникальных значений: {df[col].nunique()}")
        report.append(f"  Пропусков: {df[col].isnull().sum()} ({df[col].isnull().sum()/len(df)*100:.1f}%)")
        
        if df[col].dtype in ['int64', 'float64']:
            report.append(f"  Min: {df[col].min()}, Max: {df[col].max()}")
            report.append(f"  Среднее: {df[col].mean():.2f}")
    
    if filename:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report))
    
    return '\n'.join(report)

# Создание отчета
print(create_data_quality_report(df, 'data_quality_report.txt'))

