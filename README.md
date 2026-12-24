# 📈 Macro-Sentiment Agentic Pipeline

**[Open the live app](https://macro-sentiment-agentic-pipeline.streamlit.app/)**

![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg?logo=python&logoColor=white) ![Streamlit](https://img.shields.io/badge/Framework-Streamlit-FF4B4B.svg?logo=streamlit&logoColor=white) ![Google Gemini](https://img.shields.io/badge/AI-Google_Gemini-8E75B2.svg?logo=google&logoColor=white) ![Docker](https://img.shields.io/badge/Infrastructure-Docker-2496ED.svg?logo=docker&logoColor=white) ![MIT License](https://img.shields.io/badge/License-MIT-green.svg)

> **The news headlines in this project are simulated.** The code builds them from lists of words (`fetch_real_news_data` in `pipeline.py`), so the sentiment scores don't measure real news. The market data is real: daily Dow Jones and VIX figures from Yahoo Finance since January 2014.

A student project by a team of three: Amjad Hanini, Brandon DaSilva and Anushree Khopkar. It's for education and research. Nothing here is investment advice, and the authors aren't liable for losses from using it.

## What it does

The app marks the days when the Dow fell more than 2% or the VIX closed above 30. For any of those days, Google's Gemini model argues both sides of the market and then sums up.

- **Debate:** One Gemini call writes an optimist's view, a pessimist's view and a summary with a buy, sell or hold call. We first ran the agents as separate calls and kept hitting the free tier's rate limit. Merging them into one structured call cut API overhead about 80%.
- **Questions in plain English:** Type a question about the market data and Gemini looks up the answer in the project's database.
- **Market phases:** A clustering model (Gaussian Mixture) sorts days into standard trading, correction, and high fear.
- **Anomaly model:** The better of a Random Forest and an XGBoost model, retrained every night.
- **Themes:** A word count lists the most common words in the simulated headlines.
- **Cause-and-effect map:** Gemini draws one for a chosen date from its general knowledge. It isn't connected to a news feed.
- **Practice trading (optional):** A visitor can connect their own Alpaca practice account. A buy or sell call then goes there as a one-share order. No real money is involved, and the nightly job places no orders.

## How the data flows

1. A nightly job on GitHub Actions downloads the Dow Jones and VIX figures.
2. It builds the simulated headlines and gives each one a sentiment score with FinBERT.
3. It trains the clustering model and the anomaly model again, and saves the data in a database file.
4. The Streamlit app reads that file. Gemini only runs when a visitor asks for a debate, an answer or a map.

## Known limits

- The headlines are simulated, as said at the top.
- The anomaly label is a rule on the Dow and the VIX, and the VIX is also one of the model's two inputs. The model mostly relearns that rule, so we publish no accuracy figure.
- Training and test days are split at random and not by date.

## Run it yourself

    git clone https://github.com/amjad-hanini/Macro-Sentiment-Agentic-Pipeline.git
    cd Macro-Sentiment-Agentic-Pipeline
    pip install -r requirements.txt
    python pipeline.py
    streamlit run app.py

`pipeline.py` is needed once. It downloads the market data, builds the headlines and trains the models. With Docker instead:

    docker build -t macro-pipeline .
    docker run -p 8501:8501 macro-pipeline

The AI features need your own free Google Gemini key, which you type into the app's sidebar. No keys are stored in this repository.

## What would come next

- A real news archive in place of the simulated headlines.
- Training and test days split by date, with a label that isn't built from the inputs.

## Authors

- **Amjad Hanini**, [@amjad-hanini](https://github.com/amjad-hanini)
- **Brandon DaSilva**, [@BDaSilva03](https://github.com/BDaSilva03)
- **Anushree Khopkar**, [@Anushree-Khopkar](https://github.com/Anushree-Khopkar)

If you use this work in academic research, please cite:

    @misc{hanini2026macrosentiment,
      title={Autonomous Macro-Sentiment Agentic Pipeline},
      author={Hanini, Amjad and DaSilva, Brandon and Khopkar, Anushree},
      year={2026},
      note={Available at: https://github.com/amjad-hanini/Macro-Sentiment-Agentic-Pipeline}
    }

[MIT License](LICENSE)
