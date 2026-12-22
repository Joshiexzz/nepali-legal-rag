# Nepali Legal RAG

Ask a legal question in English and get a short research brief based on judgments of the Supreme Court of Nepal, which are written in Nepali. The brief is asked to cite a case ID for every claim, and the web app shows the original Nepali text next to it, so you can check the answer yourself.

RAG stands for retrieval augmented generation: the program first finds the relevant text, then a language model writes an answer from that text only.

![A question in English and the first matching passage in Nepali](screenshot.png)

## Why it is useful

Nepali judgments are long, and a keyword search in English finds nothing in them. This project searches by meaning, so an English question can match a Nepali passage. It also searches for the exact Nepali legal terms.

## What it does

* Takes a question in English and searches 9,046 Nepali judgments by meaning and by keyword
* Finds the 3 best passages and shows them in the original Nepali, with the case ID, the year of the decision and the type of bench
* Writes a brief in English with key principles, relevant precedents and the reasoning behind them
* Keeps what the court said apart from what the petitioner or respondent argued
* Works as a web page or in the terminal
* Keeps the search index on your computer. Only the question and the passages found are sent to Gemini

## How it works

```mermaid
flowchart TD
    A[Raw judgments in JSON] --> B[Clean the data, read the year and bench type]
    B --> C[Split into large and small chunks]
    C --> D[Turn small chunks into vectors]
    D --> E[(Qdrant index)]
    C --> K[(BM25 keyword index)]
    Q[Question in English] --> F[Turn the question into a vector]
    Q --> N[Gemini suggests Nepali legal terms]
    F --> E
    N --> K
    E --> G[Combine both result lists]
    K --> G
    G --> H[Large chunks around the best matches]
    H --> I[Gemini writes a brief with case IDs]
```

| Step | In short | Where |
| --- | --- | --- |
| Cleaning | Reads the JSON file one case at a time, so a large file doesn't fill the memory. Skips cases under 100 characters or with only a dot as the label | `data_cleaner.py` |
| Year | Reads the decision date, not the first year in the text, which is often the year the case was filed. It finds a year for 9,035 of the 9,046 judgments | `data_cleaner.py` |
| Chunking | Cuts each judgment into large chunks of 4,000 characters, and each of those into small chunks of 800. Neighbours overlap by 150 characters, so a sentence at a cut is less likely to be lost. The dataset gives 41,643 large and 259,669 small chunks | `chunker.py` |
| Embedding | A multilingual E5 model turns each small chunk into a vector. Texts with a similar meaning get similar vectors | `hybrid_retriever.py` |
| Search by meaning | Qdrant compares the question with every small chunk using cosine similarity | `hybrid_retriever.py` |
| Search by keyword | Gemini suggests a few Nepali legal terms for the question, and BM25 finds the chunks that contain them | `generator.py`, `hybrid_retriever.py` |
| Combining | Reciprocal rank fusion: a passage scores higher the nearer it is to the top of each list, so one that both searches find moves up | `hybrid_retriever.py` |
| Small to large | Small chunks make the search precise. The large chunk around each match gives the language model more context | `hybrid_retriever.py` |
| Writing | Gemini gets the question and the passages, with instructions to use only those passages, cite case IDs, and separate what the court held from what the parties argued | `generator.py` |

Indexing saves its progress after every 500 small chunks, so it can continue if it is stopped.

## Built with

* **Python**
* **[Qdrant](https://qdrant.tech)** as the vector database, running locally
* **BM25** (`rank_bm25`) for the keyword search
* **[multilingual-e5-large-nep-16384](https://huggingface.co/alphaedge-ai/multilingual-e5-large-nep-16384)** for embeddings, through Sentence Transformers
* **Gemini Flash** for the Nepali search terms and the brief
* **Streamlit** for the web page

## Run it on your computer

You need Python, a [Gemini API key](https://aistudio.google.com/apikey) and the judgments. The search uses about 4 GB of memory for the keyword index alone. The judgments are not included in this repository, so download them from the [NKP Legal Cases dataset](https://www.kaggle.com/datasets/arpansapkota/nkp-legal-cases) on Kaggle.

**1. Download and install**

```bash
git clone https://github.com/Joshiexzz/nepali-legal-rag.git
cd nepali-legal-rag
pip install -r requirements.txt
```

**2. Add your API key**

Create a file named `.env` in the project folder. Never upload this file.

```text
GEMINI_API_KEY=your_key_here
```

To check that the key works, run `python test_key.py`.

**3. Add the judgments**

Put `Raw_Legal_Cases.json` in the `data/raw` folder. The program reads this format:

```json
[
  {
    "case_id": 1,
    "case": "full text of the judgment in Nepali",
    "label": "headnote or summary of the judgment"
  }
]
```

**4. Build the index**

```bash
python main.py
```

The first run cleans the data, makes the chunks and builds the index. This can take hours for a large collection, and a graphics card makes it much faster. When it says `System Ready`, you can ask questions in the terminal. Type `exit` to stop.

**5. Open the web page**

Close the terminal version first, because only one program can use the index at a time.

```bash
streamlit run app.py
```

**If Python closes with no message on Windows**

This happened with Python 3.14, while the packages were loading. `main.py` and `app.py` load `zoneinfo` and `pandas` first to avoid it. If it still happens, use a virtual environment with Python 3.12. The data and the index don't need to be made again.

## Example questions

* How does the Supreme Court of Nepal interpret the right to a clean environment under the constitutional right to life?
* When can a court cancel a decision made by a government office?
* How is ancestral property divided between family members?

## Project structure

```text
nepali-legal-rag/
├── app.py                        the web page
├── main.py                       builds the index, then answers in the terminal
├── config.py                     file paths, chunk sizes and model names
├── test_key.py                   checks the Gemini API key
├── requirements.txt
├── .gitignore
├── screenshot.png
└── src/
    ├── data_pipeline/
    │   ├── data_cleaner.py       cleans the judgments
    │   └── chunker.py            makes the large and small chunks
    ├── retrieval/
    │   └── hybrid_retriever.py   builds the index and searches it
    └── rag_engine/
        └── generator.py          writes the brief with Gemini
```

## Limitations

* This is a research tool, not legal advice. A language model can still make mistakes, so read the original judgment before relying on an answer.
* The accuracy of the search and the briefs has not been measured yet.
* The brief needs Gemini. If one Gemini model is busy or takes too long, the program tries four others, then says so if none can answer. If it can't suggest Nepali terms, the search uses meaning only.
* The brief is based on 3 passages of up to 4,000 characters, not on the full judgments.
* A judgment repeats what each side argued before the court gives its own view, and the search can find either part. The program tells Gemini to say who is speaking, but it can get this wrong. Check the original text before you treat a statement as the court's ruling.

## Data

The judgments come from [NKP_Legal_Cases](https://www.kaggle.com/datasets/arpansapkota/nkp-legal-cases) by **Arpan Sapkota**, shared on Kaggle under the [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) licence. The licence allows sharing and adapting the data with credit, for non commercial use only, under the same licence. The data is not included in this repository.

NKP stands for Nepal Kanoon Patrika, the law journal that publishes decisions of the Supreme Court of Nepal.

## Author

**Abhinav Joshi**

GitHub: [Joshiexzz](https://github.com/Joshiexzz)
