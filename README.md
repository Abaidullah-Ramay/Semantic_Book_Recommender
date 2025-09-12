# Semantic Book Recommender
## Project overview

**Semantic Book Recommender** is a research and prototyping project that explores how modern natural‑language processing techniques can improve book discovery. It takes a **large corpus of books (~7 k titles)** from Kaggle and enriches the metadata through a series of notebooks. The project:

* Cleans and normalises the raw book metadata (ISBNs, titles, descriptions and ratings) and stores the result in `books_cleaned.csv`.

* Simplifies noisy category labels (e.g. “Biography & Autobiography”, “History” or “Poetry”) into high‑level classes such as **Fiction**, **Nonfiction** and **Children’s Nonfiction**. When a book is missing a category, a zero‑shot classifier (`facebook/bart‑large‑mnli`) predicts whether it belongs to the fiction or non‑fiction domain.

* Adds **emotion scores** for every book description using the Hugging Face model `j‑hartmann/emotion‑english‑distilroberta‑base'. These scores measure emotions such as joy, surprise, anger, fear and sadness.

* Builds a **semantic vector index** using LangChain’s Chroma database and OpenAI embeddings so that users can search for books based on the semantic similarity of their descriptions rather than exact keywords.

* Provides an easy‑to‑use **Gradio dashboard** that lets users enter a natural‑language description of a book, optionally filter by category and emotional tone, and receive a gallery of relevant books with cover images and short descriptions.

This pipeline produces a personalised recommendation experience: instead of matching on author names or genres alone, it retrieves books whose content matches the intent and feeling of the user’s query.

## Repository Structure
| Path                        | Description                                                                                                                 |
| --------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `.gitignore`                | Files and directories ignored by Git.                                                                                       |
| `LICENSE`                   | MIT Licence covering this project.                                                                                          |
| `requirements.txt`          | Python dependencies such as `pandas`, `langchain`, `chromadb`, `gradio` and Hugging Face libraries.                         |
| `books_cleaned.csv`         | Cleaned book metadata (ISBNs, titles, categories, ratings, etc.).                                                           |
| `books_with_categories.csv` | Cleaned metadata plus high‑level category labels.                                                                           |
| `books_with_emotions.csv`   | Final dataset with category labels and emotion scores; used by the dashboard.                                               |
| `tagged_description.txt`    | Plain‑text file containing an ISBN followed by the corresponding book description; used to build the vector index.          |
| `gradio-dashboard.py`       | Main application script that loads `books_with_emotions.csv`, builds a Chroma vector store and launches a Gradio interface. |
| `data-exploration.ipynb`    | Notebook to download the Kaggle dataset, explore and clean the raw data, and create `books_cleaned.csv`.                    |
| `text-classification.ipynb` | Notebook to map raw categories to high‑level classes and perform zero‑shot classification on missing entries.               |
| `sentiment-analysis.ipynb`  | Notebook that computes emotion scores for each book using a Hugging Face model.                                             |
| `vector-search.ipynb`       | Notebook exploring how to build a Chroma semantic search index using OpenAI embeddings.                                     |

The notebooks document the data‑processing steps in detail and can be run independently if you wish to reproduce or customise the pipeline.

## Installation
The project requires **Python 3.10 or above**. To set up a local environment:

**1. Clone the repository:**
```
git clone https://github.com/Abaidullah-Ramay/Semantic_Book_Recommender.git
cd Semantic_Book_Recommender
```

**2. Create a virtual environment (recommended):**
```
python3 -m venv .venv
source .venv/bin/activate  # or `.venv\Scripts\activate` on Windows
```

**3. Install dependencies:**
```
pip install -r requirements.txt
```

**4. Configure API keys:**
* OpenAI – The semantic search uses OpenAI embeddings. Create a `.env` file in the project root and add your OpenAI API key:
```
OPENAI_API_KEY=your-openai-key-here
```
* (Optional) **Hugging Face** – If you run the notebooks locally, make sure you have access to the Hugging Face models used for category and emotion classification.

## Usage
### Running the Gradio dashboard
Once dependencies and environment variables are configured, launch the book recommender with:
```
python gradio-dashboard.py
```

This command starts a local web server and opens a Gradio interface. In the interface you can:

**1. Enter a query** – Describe the type of story you’re interested in (e.g. “a coming‑of‑age story about forgiveness”).

**2. Select a category** – Choose from `All`, `Fiction`, `Nonfiction` or `Children’s Nonfiction`. The list of categories is dynamically constructed from the dataset.

**3. Select an emotional tone** – Choose how you want the recommendations to feel (e.g. Happy, Surprising, Sad, etc.). The dashboard sorts the results by the corresponding emotion scores.

**4. Click “Find recommendations”** – The system performs a semantic search on the vector index and returns up to 16 books that best match your query, with covers and truncated descriptions.

## Programmatic use
The `gradio-dashboard.py` script defines two functions that can be imported in your own code:
```
from gradio-dashboard import retrieve_semantic_recommendations, recommend_books

# Retrieve a DataFrame of recommended books
df = retrieve_semantic_recommendations(
    query="mystery on a remote island",
    category="Fiction",
    tone="Suspenseful",
    initial_top_k=50,
    final_top_k=10,
)

# Convert the DataFrame into a list of (image_url, caption) tuples
gallery_items = recommend_books(
    query="mystery on a remote island",
    category="Fiction",
    tone="Suspenseful",
)
```

These functions handle the vector search, category filtering and emotion‑based sorting for you.

## Reproducing the data pipeline
If you want to rebuild the datasets or explore the processing steps:

1. Run `data-exploration.ipynb` to download the Kaggle dataset, remove entries with missing or extremely short descriptions and save the cleaned file as `books_cleaned.csv`.

2. Run `text-classification.ipynb` to map raw categories into high‑level classes and perform zero‑shot classification for missing labels. This notebook creates `books_with_categories.csv`.

3. Run `sentiment-analysis.ipynb` to compute emotion scores for each book description using a Hugging Face model. The notebook appends these scores to the dataset and writes `books_with_emotions.csv`.

4. Optionally explore `vector-search.ipynb` to build a Chroma index and experiment with different embedding models.

## Data and pretrained models
### Data
The raw data comes from the [7k Books with Metadata](https://www.kaggle.com/datasets/dylanjcastillo/7k-books-with-metadata) dataset on Kaggle. Each entry contains an ISBN‑13, ISBN‑10, title, subtitle, authors, categories, Google Books cover thumbnail, description, publication year, average rating, page count and ratings count. After cleaning and enrichment, the final dataset (`books_with_emotions.csv`) contains the following columns:
| Column                                        | Description                                                                                                        |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `isbn13`, `isbn10`                            | Book identifiers.                                                                                                  |
| `title`, `authors`                            | Title and semicolon‑separated author names.                                                                        |
| `categories`                                  | Original categories from the data source.                                                                          |
| `simple_categories`                           | High‑level categories derived from a mapping and zero‑shot predictions.                                            |
| `description`                                 | Free‑text description of the book.                                                                                 |
| `joy`, `surprise`, `anger`, `fear`, `sadness` | Emotion scores produced by the Hugging Face classifier.                                                            |
| `thumbnail`, `large_thumbnail`                | Links to the book’s cover image; `large_thumbnail` appends a query parameter to fetch a higher‑resolution version. |

## Models and libraries
* **Data cleaning and handling** – `pandas` and `numpy`.

* **Zero‑shot category classification** – Hugging Face’s `facebook/bart‑large‑mnli` model via the transformers pipeline API.

* **Emotion analysis** – Hugging Face’s `j‑hartmann/emotion‑english‑distilroberta‑base` model.

* **Semantic embeddings** – OpenAI embeddings through the `langchain-openai` wrapper; a `.env` file is used to load your API key.

* **Vector database** – [Chroma](https://www.trychroma.com/) via `langchain-chroma`, which stores the embeddings and provides similarity search operations.

* **User interface** – [Gradio](https://www.gradio.app/), using the “Glass” theme to build an interactive web interface.

## Features
* **Semantic search:** query books based on a natural‑language description rather than keywords or titles. The vector index retrieves the most semantically similar books.

* **Category filtering:** filter results by high‑level categories such as Fiction, Nonfiction or Children’s Nonfiction.

* **Emotion‑based sorting:** choose an emotional tone (Happy, Surprising, Angry, Suspenseful or Sad) and have results sorted by the corresponding emotion score.

* **Beautiful gallery view:** see recommended books as a grid of cover images with concise captions including the title, authors and the first few sentences of the description.

* **End‑to‑end pipeline:** notebooks and scripts cover data cleaning, category simplification, emotion analysis, vector indexing and user interaction, making it easy to adapt or extend the workflow.

## Results and examples
When you run the Gradio dashboard and search for a description, the system returns up to sixteen books sorted by semantic relevance and emotional tone. For illustration, here are a few entries from the dataset that the system can recommend (fields truncated for brevity):
| Title              | Author(s)                        | Category            |
| ------------------ | -------------------------------- | ------------------- |
| **Gilead**         | Marilynne Robinson               | Fiction             |
| **Spider's Web**   | Charles Osborne; Agatha Christie | Detective & mystery |
| **Rage of Angels** | Sidney Sheldon                   | Fiction             |

Entering a query like “a story about forgiveness” with the tone set to Happy will rank books with higher joy scores and positive themes. Selecting the tone Suspenseful will prioritise books with higher fear scores, leading to thriller or mystery recommendations. Because the recommendations are based on semantic similarity of the descriptions and not just keyword matches, the system can surface relevant books even when the titles or categories are different.

## Contributing
Contributions are welcome! If you have ideas for improving the recommendation algorithm, adding new data sources or enhancing the user interface:

1. **Fork the repository** and create a branch for your feature or fix.

2. Run the notebooks to reproduce the data pipeline and ensure your changes do not break existing functionality.

3. Follow the existing code style and add comments/docstrings where appropriate.

4. Submit a pull request with a clear description of your changes. Bug reports and discussion via issues are also appreciated.

For major changes or suggestions, please open an issue first to discuss what you would like to change.

## License
This project is distributed under the **MIT License**. You are free to use, modify and distribute the code and datasets as long as you include the original copyright notice and licence in your derivative works.
