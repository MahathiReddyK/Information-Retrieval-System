# SmartDoc – Information Retrieval System (IRS)

SmartDoc is a Python mini-project for Assignment 1 Part B. It demonstrates text preprocessing, Boolean document retrieval, inverted indexing, permuterm indexing and edit distance through a Streamlit interface.

## Features
1. Text preprocessing with NLTK: tokenization, lowercase conversion, stop-word removal, stemming and optional lemmatization.
2. Boolean retrieval: AND, OR, NOT and parentheses.
3. Inverted index: maps each processed term to matching document IDs.
4. Permuterm index: generates all rotations of a word followed by `$`.
5. Edit distance: Levenshtein distance and dynamic-programming table.
6. Library/function reference table.

## Project structure
```text
SmartDoc_IRS/
├── app.py
├── requirements.txt
├── README.md
└── sample_documents/
    ├── D1.txt
    ├── D2.txt
    └── D3.txt
```

## Run locally
Use Python 3.9 or later.

```bash
python -m venv venv
```

Activate the environment:

**Windows**
```bash
venv\Scripts\activate
```

**macOS/Linux**
```bash
source venv/bin/activate
```

Install dependencies and run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the NLTK stopwords and WordNet datasets. An internet connection may be needed for this initial download.

## Example tests
- Preprocessing input: `The students are learning computers`
- Boolean queries: `students AND learning`, `artificial OR students`, `NOT students`
- Permuterm input: `cat` → `cat$`, `at$c`, `t$ca`, `$cat`
- Edit distance: `cat` to `cut` → distance `1`

## Notes
- The app starts with three sample documents. You can add more from the Overview page.
- Boolean query terms are processed using the same preprocessing function as the documents.
- This is an educational demonstration, not a production search engine.

## Author
Add your name, class, group number and institution here before submitting.
