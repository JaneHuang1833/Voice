import os
import pandas as pd
import pandas_datareader.data as web
import datetime
import numpy as np
from tqdm import tqdm
import glob


ROOT_DIR = r"D:\JaneHuang\voice\earningscall_full\ex_sp500" 
TICKER_SUFFIX = '.US'  
DATE_COL = 'meeting_date2'  
DATE_FORMAT = '%m/%d/%Y'  # 原始日期格式 MM/DD/YYYY


def get_stooq_full_data(ticker, start_date, end_date, output_file):
    """
    核心下载逻辑：从 Stooq 提取数据并合成因子
    """
    try:
        start = datetime.datetime.strptime(start_date, '%Y-%m-%d')
        end = datetime.datetime.strptime(end_date, '%Y-%m-%d')

        stooq_ticker = f"{ticker}{TICKER_SUFFIX}" if not ticker.endswith(TICKER_SUFFIX) else ticker

        df = web.DataReader(stooq_ticker, 'stooq', start, end)

        if df is None or df.empty:
            return False, "Stooq 返回数据为空"

        df = df.sort_index()

        df['Returns'] = df['Close'].pct_change()

        # Parkinson 波动率
        df['Parkinson_Vol'] = np.sqrt(1 / (4 * np.log(2)) * (np.log(df['High'] / df['Low'])**2))

        # Garman-Klass 波动率
        df['GK_Vol'] = np.sqrt(0.5 * (np.log(df['High'] / df['Low'])**2) -
                               (2 * np.log(2) - 1) * (np.log(df['Close'] / df['Open'])**2))

        # 价格位置与形态
        df['Intraday_Range'] = (df['High'] - df['Low']) / df['Close']
        df['Overnight_Gap'] = (df['Open'] - df['Close'].shift(1)) / df['Close'].shift(1)
        df['Upper_Shadow'] = (df['High'] - np.maximum(df['Close'], df['Open'])) / df['Close']
        df['Lower_Shadow'] = (np.minimum(df['Close'], df['Open']) - df['Low']) / df['Close']

        # 量能类
        df['Volume_Change'] = df['Volume'].pct_change()
        df['Est_Amount'] = df['Close'] * df['Volume']
        df['Illiquidity'] = np.abs(df['Returns']) / (df['Est_Amount'] / 1e6 + 1e-9) # 加极小值防0除

        # 清理 NaN 并保存
        df.dropna(inplace=True)
        df.to_csv(output_file)
        return True, "成功"

    except Exception as e:
        return False, str(e)

def process_pipeline():
    if not os.path.exists(ROOT_DIR):
        print(f"错误：找不到根目录 {ROOT_DIR}")
        return

    companies = [d for d in os.listdir(ROOT_DIR) if os.path.isdir(os.path.join(ROOT_DIR, d))]
    print(f"找到 {len(companies)} 个公司文件夹，准备开始处理...")

    for company in tqdm(companies, desc="总体进度"):
        company_path = os.path.join(ROOT_DIR, company)

        try:
            quarters = [d for d in os.listdir(company_path)
                        if os.path.isdir(os.path.join(company_path, d)) and 'Q' in d]

            if not quarters:
                continue

            quarters.sort()

            earliest_q = quarters[0]
            earliest_meta_pattern = os.path.join(company_path, earliest_q, "*_meta.csv")
            earliest_meta_files = glob.glob(earliest_meta_pattern)

            if not earliest_meta_files:
                raise FileNotFoundError(f"在 {earliest_q} 中找不到 meta 文件")

            df_start_meta = pd.read_csv(earliest_meta_files[0])

            start_dates = pd.to_datetime(df_start_meta[DATE_COL], format=DATE_FORMAT)
            start_date_str = start_dates.min().strftime('%Y-%m-%d')

       
            latest_q = quarters[-1]
            latest_meta_pattern = os.path.join(company_path, latest_q, "*_meta.csv")
            latest_meta_files = glob.glob(latest_meta_pattern)

            if not latest_meta_files:
                raise FileNotFoundError(f"在 {latest_q} 中找不到 meta 文件")

            df_end_meta = pd.read_csv(latest_meta_files[0])
           
            end_dates = pd.to_datetime(df_end_meta[DATE_COL], format=DATE_FORMAT)
            end_date_str = end_dates.max().strftime('%Y-%m-%d')

        
            output_path = os.path.join(company_path, f"{company}_stock_data.csv")

            success, message = get_stooq_full_data(company, start_date_str, end_date_str, output_path)

            if not success:
                print(f"\n[错误] 公司 {company}: {message}")

        except Exception as e:
            print(f"\n[跳过] 公司 {company} 处理出错: {e}")
            continue

if __name__ == "__main__":
    process_pipeline()
