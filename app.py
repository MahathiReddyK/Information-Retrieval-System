import re
from collections import defaultdict

import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import TreebankWordTokenizer

# Download the small NLTK datasets needed by this application.
@st.cache_resource
def load_nltk_resources():
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)
    return (
        set(stopwords.words("english")),
        PorterStemmer(),
        WordNetLemmatizer(),
        TreebankWordTokenizer(),
    )

STOP_WORDS, STEMMER, LEMMATIZER, TOKENIZER = load_nltk_resources()


def preprocess_text(text, remove_stopwords=True, use_stemming=True,
                    use_lemmatization=False):
    """Tokenize, lowercase, remove punctuation/stopwords, stem or lemmatize."""
    tokens = TOKENIZER.tokenize(text.lower())
    tokens = [re.sub(r"[^a-z0-9]", "", token) for token in tokens]
    tokens = [token for token in tokens if token]
    if remove_stopwords:
        tokens = [token for token in tokens if token not in STOP_WORDS]
    if use_lemmatization:
        tokens = [LEMMATIZER.lemmatize(token) for token in tokens]
    if use_stemming:
        tokens = [STEMMER.stem(token) for token in tokens]
    return tokens


def build_inverted_index(processed_docs):
    """Map each term to the set of documents containing that term."""
    index = defaultdict(set)
    for doc_id, words in processed_docs.items():
        for word in words:
            index[word].add(doc_id)
    return dict(index)


def boolean_search(query, index, all_docs):
    """Evaluate Boolean queries containing terms, AND, OR, NOT and parentheses."""
    tokens = re.findall(r"\(|\)|[A-Za-z0-9_]+", query)
    if not tokens:
        raise ValueError("Enter a Boolean query.")

    position = 0

    def parse_or():
        nonlocal position
        result = parse_and()
        while position < len(tokens) and tokens[position].upper() == "OR":
            position += 1
            result = result | parse_and()
        return result

    def parse_and():
        nonlocal position
        result = parse_unary()
        while position < len(tokens) and tokens[position].upper() == "AND":
            position += 1
            result = result & parse_unary()
        return result

    def parse_unary():
        nonlocal position
        if position < len(tokens) and tokens[position].upper() == "NOT":
            position += 1
            return set(all_docs) - parse_unary()
        return parse_primary()

    def parse_primary():
        nonlocal position
        if position >= len(tokens):
            raise ValueError("Query is incomplete.")
        token = tokens[position]
        if token == "(":
            position += 1
            result = parse_or()
            if position >= len(tokens) or tokens[position] != ")":
                raise ValueError("Missing closing parenthesis.")
            position += 1
            return result
        if token == ")" or token.upper() in {"AND", "OR"}:
            raise ValueError(f"Unexpected token: {token}")
        position += 1
        terms = preprocess_text(token)
        if not terms:
            return set()
        result = set(all_docs)
        for term in terms:
            result &= set(index.get(term, set()))
        return result

    answer = parse_or()
    if position != len(tokens):
        raise ValueError(f"Unexpected token: {tokens[position]}")
    return sorted(answer)


def generate_permuterm(word):
    """Generate all rotations of word followed by the $ end marker."""
    word = word.strip().lower()
    if not word or not word.isalpha():
        raise ValueError("Enter a word containing letters only.")
    marked_word = word + "$"
    return [marked_word[i:] + marked_word[:i]
            for i in range(len(marked_word))]


def edit_distance(word1, word2):
    """Return Levenshtein distance and the dynamic-programming matrix."""
    a, b = word1.lower(), word2.lower()
    rows, cols = len(a) + 1, len(b) + 1
    dp = [[0] * cols for _ in range(rows)]

    for i in range(rows):
        dp[i][0] = i
    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,       # deletion
                dp[i][j - 1] + 1,       # insertion
                dp[i - 1][j - 1] + cost # substitution
            )
    return dp[-1][-1], dp


DEFAULT_DOCUMENTS = {
    "D1.txt": "Artificial intelligence is changing the world.",
    "D2.txt": "Students are learning information retrieval.",
    "D3.txt": "Artificial intelligence can help students learn.",
}

st.set_page_config(page_title="SmartDoc IRS", page_icon="🔎",
                   layout="wide")
st.title("🔎 SmartDoc – Information Retrieval System")
st.caption("A mini Information Retrieval System built with Python, NLTK and Streamlit.")

with st.sidebar:
    st.header("Navigation")
    section = st.radio(
        "Choose a module",
        ["Overview", "Text Preprocessing", "Boolean Retrieval",
         "Inverted Index", "Permuterm Index", "Edit Distance",
         "Libraries & Functions"]
    )
    st.divider()
    st.write("**Assignment 1 – Part B**")
    st.caption("Python • NLTK • Pandas • Streamlit")

if "documents" not in st.session_state:
    st.session_state.documents = DEFAULT_DOCUMENTS.copy()

documents = st.session_state.documents
processed_docs = {
    doc_id: preprocess_text(text)
    for doc_id, text in documents.items()
}
inverted_index = build_inverted_index(processed_docs)
all_doc_ids = set(documents)

if section == "Overview":
    st.subheader("Project Overview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Documents", len(documents))
    c2.metric("Indexed terms", len(inverted_index))
    c3.metric("Modules", 5)
    st.write("This application demonstrates the main techniques in the assignment.")
    st.markdown("""
    - **Preprocessing:** clean and normalize text using NLTK.
    - **Boolean retrieval:** search documents with AND, OR, NOT and parentheses.
    - **Inverted index:** find which documents contain each processed term.
    - **Permuterm index:** generate rotations of a word with the `$` marker.
    - **Edit distance:** calculate the minimum insertions, deletions and substitutions.
    """)
    st.subheader("Sample document collection")
    st.dataframe(pd.DataFrame(
        [{"Document": k, "Content": v} for k, v in documents.items()]
    ), use_container_width=True)
    with st.expander("Add a document"):
        new_id = st.text_input("Document name", placeholder="D4.txt")
        new_text = st.text_area("Document text")
        if st.button("Add document"):
            if new_id.strip() and new_text.strip():
                documents[new_id.strip()] = new_text.strip()
                st.success("Document added. Open another module to use it.")
                st.rerun()
            else:
                st.warning("Enter both a document name and document text.")

elif section == "Text Preprocessing":
    st.subheader("Text Preprocessing")
    raw_text = st.text_area(
        "Enter text",
        "The students are learning computers and information retrieval."
    )
    col1, col2, col3 = st.columns(3)
    remove_sw = col1.checkbox("Remove stop words", True)
    stemming = col2.checkbox("Apply stemming", True)
    lemmatization = col3.checkbox("Apply lemmatization", False)
    if st.button("Preprocess text"):
        output = preprocess_text(raw_text, remove_sw, stemming, lemmatization)
        st.write("**Original text**")
        st.info(raw_text)
        st.write("**Processed tokens**")
        st.code(str(output))
        st.write("**Processed text**")
        st.success(" ".join(output))
    st.subheader("Preprocessed document collection")
    st.dataframe(pd.DataFrame([
        {"Document": doc_id, "Processed words": ", ".join(words)}
        for doc_id, words in processed_docs.items()
    ]), use_container_width=True)

elif section == "Boolean Retrieval":
    st.subheader("Boolean Retrieval")
    st.write("Use terms with **AND**, **OR**, **NOT**, and parentheses.")
    query = st.text_input("Boolean query", "artificial OR students")
    st.caption("Examples: students AND learning | artificial OR students | NOT students | (artificial OR students) AND learning")
    if st.button("Search documents"):
        try:
            matches = boolean_search(query, inverted_index, all_doc_ids)
            st.write("**Query:**", query)
            if matches:
                st.success(f"Matching documents: {', '.join(matches)}")
                st.dataframe(pd.DataFrame([
                    {"Document": doc_id, "Content": documents[doc_id]}
                    for doc_id in matches
                ]), use_container_width=True)
            else:
                st.warning("No matching documents found.")
        except ValueError as error:
            st.error(str(error))

elif section == "Inverted Index":
    st.subheader("Inverted Index")
    st.write("Each processed term is mapped to the documents in which it occurs.")
    rows = [
        {"Term": term, "Documents": ", ".join(sorted(doc_ids))}
        for term, doc_ids in sorted(inverted_index.items())
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

elif section == "Permuterm Index":
    st.subheader("Permuterm Index Generator")
    word = st.text_input("Enter a word", "cat")
    if st.button("Generate permuterm index"):
        try:
            rotations = generate_permuterm(word)
            st.write(f"**Permuterm entries for {word.upper()}**")
            st.dataframe(pd.DataFrame({
                "No.": range(1, len(rotations) + 1),
                "Rotation": rotations
            }), use_container_width=True)
        except ValueError as error:
            st.error(str(error))
    st.caption("A $ symbol is appended to the word, then every rotation is generated.")

elif section == "Edit Distance":
    st.subheader("Edit Distance Calculator")
    col1, col2 = st.columns(2)
    word1 = col1.text_input("Source word", "cat")
    word2 = col2.text_input("Target word", "cut")
    if st.button("Calculate edit distance"):
        distance, matrix = edit_distance(word1, word2)
        st.metric("Minimum edit distance", distance)
        st.write("**Dynamic Programming Table**")
        st.dataframe(pd.DataFrame(
            matrix,
            index=["ε"] + list(word1.lower()),
            columns=["ε"] + list(word2.lower())
        ), use_container_width=True)
        st.caption("Allowed operations: insertion, deletion and substitution (each costs 1).")

elif section == "Libraries & Functions":
    st.subheader("Libraries, functions and their purposes")
    library_data = [
        ["NLTK", "TreebankWordTokenizer().tokenize()", "Splits text into tokens."],
        ["NLTK", "stopwords.words('english')", "Provides English stop words."],
        ["NLTK", "PorterStemmer().stem()", "Reduces words to stems."],
        ["NLTK", "WordNetLemmatizer().lemmatize()", "Converts words to dictionary base forms."],
        ["Python re", "re.findall()", "Extracts tokens and Boolean operators."],
        ["Python re", "re.sub()", "Removes unwanted characters."],
        ["collections", "defaultdict(set)", "Builds term-to-document mappings."],
        ["Pandas", "pd.DataFrame()", "Displays results in tabular form."],
        ["Streamlit", "st.text_input()", "Accepts user input."],
        ["Streamlit", "st.button()", "Runs an operation when clicked."],
        ["Streamlit", "st.dataframe()", "Displays interactive tables."],
        ["Python", "set operations", "Performs Boolean AND, OR and NOT."],
    ]
    st.dataframe(pd.DataFrame(
        library_data, columns=["Library", "Function", "Purpose"]
    ), use_container_width=True)
    st.info("The application uses NLTK for natural language preprocessing and Pandas/Streamlit for presenting results.")
