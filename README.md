<h1 align="center">📈 Autonomous Macro-Sentiment Agentic Pipeline</h1>

<p align="center">
  <a href="https://macro-sentiment-agentic-pipeline.streamlit.app/"><strong>Live Dashboard</strong></a> ·
  <a href="#-quickstart--development"><strong>Quickstart</strong></a> ·
  <a href="#-tech-stack--api-costs"><strong>Tech Stack & Costs</strong></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-blue.svg?logo=python&logoColor=white" alt="Python 3.10">
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B.svg?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/AI-Google_Gemini-8E75B2.svg?logo=google&logoColor=white" alt="Gemini AI">
  <img src="https://img.shields.io/badge/Infrastructure-Docker-2496ED.svg?logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License">
</p>

> **The news headlines in this project are simulated.** The code builds them from lists of words (`fetch_real_news_data` in `pipeline.py`), so the sentiment scores don't measure real news. The market data is real: daily Dow Jones and VIX figures from Yahoo Finance since January 2014.

> **Disclaimer:** This project is produced solely for educational and academic research purposes. Nothing in this repository constitutes investment advice, a solicitation, or a recommendation to buy, sell, or hold any security or financial instrument. Trading is risky. The creators are not liable for any financial losses incurred from using this simulated system.

> **🧠 Bull vs. Bear AI Debate** • **📊 Nightly ML Model Training** • **⚡ Optional Paper Trading** • **🐳 Docker Containerized**

## 📖 Overview
An AI pipeline that combines market volatility with sentiment scores to flag unusual market days. AI analysts then debate those days, and their verdict can go to a practice trading account. It's a student project by a team of three.

### 🌟 What's Inside
* **⚖️ Bull vs. Bear Debate:** An optimistic and a pessimistic AI analyst argue about a chosen day, and a judge sums up with a buy, sell or hold verdict. The app first looks up that day's numbers in the database and puts them in the prompt (a simple form of RAG). All roles run in one structured Gemini call. Separate calls kept hitting the free tier's rate limit, and merging them cut API overhead about 80%.
* **🤖 Database Agent:** Ask a question in plain English. Gemini 2.5 Flash turns it into a database query and shows the answer.
* **📊 Offline ML Clustering & Prediction:** Gaussian Mixture Models sort days into standard trading, correction, and high fear. The better of an XGBoost and a Random Forest model flags anomalies. A nightly job trains them, so the app only has to load the result.
* **🌐 MapReduce & Stop-Word Filtering:** A MapReduce-style word count in Python goes through the simulated headlines and lists the top crisis themes.
* **🕸️ Knowledge Graph:** Gemini draws a cause-and-effect map for a chosen date from its general knowledge. It isn't connected to a news feed.
* **💸 Optional Paper Trading:** Visitors can connect their own Alpaca practice account. A buy or sell verdict then goes there as a one-share practice order. No real money is involved.

---

## 🏗️ System Architecture (Medallion Data Pipeline)

~~~mermaid
graph TD;
    A[Yahoo Finance prices and simulated headlines] -->|Nightly job| B(Bronze: raw data);
    B -->|FinBERT sentiment scores| C(Silver: scored headlines joined with prices);
    C -->|GMM, XGBoost and Random Forest training| D[(Gold: database and saved models)];
    D -->|Numbers of the chosen day| E{Gemini 2.5 Flash debate};
    D -->|Charts, themes, market phases| G[Streamlit dashboard];
    E -->|Verdict| G;
    E -.->|Optional| F[Alpaca paper trading];
~~~

The pipeline follows the idea of a **Medallion architecture**, in three stages:

1. **Bronze (raw data):** A nightly job downloads the Dow Jones and VIX figures from Yahoo Finance and builds the simulated headlines.
2. **Silver (scored data):** A **FinBERT** model gives the headlines a sentiment score, and the scores are joined with the market figures.
3. **Gold (ready to use):** **XGBoost**, **Random Forest** and **Gaussian Mixture** models are trained and saved as `.pkl` files next to the database. The Streamlit dashboard reads both.

---

## 🗂️ Repository Structure

    Macro-Sentiment-Agentic-Pipeline/
    ├── .github/workflows/
    │   └── pipeline.yml         # Nightly job on GitHub Actions
    ├── app.py                   # Streamlit dashboard
    ├── pipeline.py              # Market data, sentiment scores, model training, daily report
    ├── macro_data.db            # Database the dashboard reads, updated nightly
    ├── champion_model.pkl       # Trained anomaly model
    ├── gmm_model.pkl            # Trained clustering model
    ├── final_report.tex         # Template of the one-page daily report
    ├── final_report.pdf         # The report, rebuilt nightly
    ├── requirements.txt         # Python dependencies
    ├── Dockerfile               # Container setup
    ├── .gitignore               # Files kept out of the repository
    ├── LICENSE                  # MIT License
    └── README.md                # This page

---

## 💻 Tech Stack & API Costs

| Service / Technology | Role in the Project | Cost |
|----------------------|----------------------|----------------------|
| **Google Gemini 2.5 Flash** | AI debate, database agent, knowledge graph | Free tier |
| **HuggingFace FinBERT** | Sentiment scores for the headlines | $0, runs in the nightly job |
| **Scikit-Learn & XGBoost** | Anomaly model, Gaussian Mixture Models | $0, runs in the nightly job |
| **MapReduce-style word count** | Top crisis themes, stop-word filtering | $0, plain Python |
| **Alpaca Trade API** | Optional paper trading | $0 |
| **GitHub Actions** | Nightly job | Free tier |
| **Streamlit Community Cloud** | Live dashboard hosting | Free tier |

---

## 🚀 Quickstart & Development

> **🗝️ Prerequisite:** The AI features need your own free Google Gemini key, and paper trading needs your own Alpaca practice account. You enter them in the app's sidebar.

**Option A: Standard Python Run**

    # 1. Clone the repository
    git clone https://github.com/amjad-hanini/Macro-Sentiment-Agentic-Pipeline.git
    cd Macro-Sentiment-Agentic-Pipeline

    # 2. Install dependencies
    pip install -r requirements.txt

    # 3. Refresh the data and the models (optional, a copy is already in the repository)
    python pipeline.py

    # 4. Launch the Streamlit dashboard
    streamlit run app.py

**Option B: Docker Deployment**

    # 1. Build the Docker image
    docker build -t macro-pipeline .

    # 2. Run the container
    docker run -p 8501:8501 macro-pipeline

---

## ☁️ Cloud Deployment & Security
The live dashboard runs on Streamlit Community Cloud. Visitors enter their own keys in the sidebar, and keys for the nightly job live in **GitHub Actions Secrets**. No keys are stored in this repository.

---

## ⚠️ Known Limits
* The headlines are simulated, as said at the top.
* The anomaly label is a rule: the Dow fell more than 2%, or the VIX closed above 30. The VIX is also one of the model's two inputs, so the model mostly relearns that rule. That's why there's no accuracy figure here.
* Training and test days are split at random and not by date.

---

## 📈 Roadmap & Future Scaling
* **Real News:** Replace the simulated headlines with a real news archive, then add SEC filings and posts from X.
* **Fairer Testing:** Split training and test days by date, with a label that isn't built from the inputs.
* **Distributed Computing:** Move the word count to **Apache PySpark** so it can run on a cluster.

---

## 📝 License & Citation
MIT License - see [LICENSE](LICENSE) for details.

If you use this work in academic research, please cite:

    @misc{hanini2026macrosentiment,
       title={Autonomous Macro-Sentiment Agentic Pipeline},
       author={Hanini, Amjad and DaSilva, Brandon and Khopkar, Anushree},
       year={2026},
       note={Available at: https://github.com/amjad-hanini/Macro-Sentiment-Agentic-Pipeline}
    }

## 👨‍💻 Authors
* **Amjad Hanini** | GitHub: [@amjad-hanini](https://github.com/amjad-hanini)
* **Brandon DaSilva** | GitHub: [@BDaSilva03](https://github.com/BDaSilva03)
* **Anushree Khopkar** | GitHub: [@Anushree-Khopkar](https://github.com/Anushree-Khopkar)
