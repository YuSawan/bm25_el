from logging import INFO, getLogger
from typing import Literal, Union

import bm25s
import numpy as np
from bm25s.hf import BM25HF
from bm25s.tokenization import Tokenized
from datasets import Dataset

from .dictionary import EntityDictionary
from .stopwords import ENGLISH_STOP_WORDS, JAPANESE_STOP_WORDS

logger = getLogger(__name__)
logger.setLevel(INFO)

def whitespace_tokenize(texts: Union[str, list[str]]) -> Tokenized:
    def _tokenize(text: list[str]) -> list[str]:
        return [token for token in text]

    corpus_token = bm25s.tokenize(texts, token_pattern=r"(?u)\b[\w#]+\b", stopwords=list(ENGLISH_STOP_WORDS), stemmer=_tokenize)
    return corpus_token


def sudachi_tokenize(
        texts: Union[str, list[str]],
        mode: Literal["A", "B", "C"] = "C",
        sudachi_dict: Literal["small", "core", "full"] = "core",
        stopwords: list[str] = list(JAPANESE_STOP_WORDS),
        pos_filter: list[str] = ["名詞","動詞","形容詞"],
    ) -> Tokenized:
    from sudachipy import dictionary, tokenizer

    if isinstance(texts, str):
        texts = [texts]

    if mode not in ["A", "B", "C"]:
        raise ValueError(f"Mode must be one of 'A', 'B', or 'C', but got {mode}")
    mode = getattr(tokenizer.Tokenizer.SplitMode, mode)

    if sudachi_dict not in ["small", "core", "full"]:
        raise ValueError(f"SUDACHI dictionary must be one of 'small', 'core', or 'full', but got {sudachi_dict}")
    tokenizer_obj = dictionary.Dictionary(dict=sudachi_dict).create()

    corpus_ids = []
    token_to_idx: dict[str, int] = {}
    for text  in texts:
        morphs = tokenizer_obj.tokenize(text, mode)
        tokens = []
        for m in morphs:
            if pos_filter is None or any(m.part_of_speech()[0].startswith(pos) for pos in pos_filter):
                token = m.normalized_form()
                if token not in stopwords:
                    tokens.append(token)
        doc_ids = []
        for token in tokens:
            if token not in token_to_idx:
                token_to_idx[token] = len(token_to_idx)
            token_id = token_to_idx[token]
            doc_ids.append(token_id)
        corpus_ids.append(doc_ids)

    return Tokenized(ids=corpus_ids, vocab=token_to_idx)


class BM25Retriever:
    def __init__(
            self,
            dictionary: EntityDictionary,
            lang: str = 'en'
        ) -> None:
            self.dictionary = dictionary
            self.meta_ids_to_keys: dict[int, str] = {}
            if lang == 'en':
                self.tokenize_func = whitespace_tokenize
            elif lang == 'ja':
                self.tokenize_func = sudachi_tokenize
            else:
                raise ValueError(f"Language {lang} is not supported. Supported languages are 'en' and 'ja'.")

    def build_index(self) -> None:
        self.index = BM25HF()
        self.meta_ids_to_keys = {i: idx for i, idx in enumerate(self.dictionary.entity_ids)}
        self.corpus_tokens = self.tokenize_func(self.dictionary.entity_dict["description"])
        self.index.index(self.corpus_tokens)

    def search_knn(self, query: str|list[str], top_k: int, n_threads: int = -1) -> tuple[np.ndarray, np.ndarray]:
        if top_k <= 0:
            raise RuntimeError("K is zero or under zero.")
        if top_k > len(self.dictionary):
            top_k = len(self.dictionary)
            logger.warning(f"K is over size of dictionary. K is modified to size of dictionary to {len(self.dictionary)}")

        query_tokens = self.tokenize_func(query)
        results, scores = self.index.retrieve(query_tokens, k=top_k, n_threads=n_threads)
        return scores, results

    def get_hard_negatives(self, dataset: Dataset, top_k: int, n_threads: int = -1) -> tuple[list[list[str]], list[list[str]]]:
        queries, labels = [], []
        max_entities_in_data = 1
        for data in dataset:
            for example in data["examples"]:
                text = example["text"]
                for ent in example["entities"]:
                    queries.append(text[ent["start"]: ent["end"]])
                    labels.append(ent['label'])
                    max_entities_in_data = max(max_entities_in_data, len(ent['label']))
        _, results = self.search_knn(queries, top_k=top_k+max_entities_in_data, n_threads=n_threads)

        hard_negative_ids, candidate_ids = [], []
        for i in range(results.shape[0]):
            indices = [self.dictionary[j].id for j in results[i].tolist()]
            candidate_ids.append(indices[:top_k])
            for label in labels[i]:
                if label in indices:
                    indices.remove(label)
            indices = indices[:top_k]
            hard_negative_ids.append(indices)
        return candidate_ids, hard_negative_ids

    def dump(self, index_path: str) -> None:
        self.serialize(index_path)

    def serialize(self, output_dir: str) -> None:
        logger.info("Serializing index to %s", output_dir)
        self.index.save(output_dir)

    def deserialize_from(self, index_dir: str) -> None:
        logger.info("Deserializing index from %s", index_dir)
        self.meta_ids_to_keys = {i: idx for i, idx in enumerate(self.dictionary.entity_ids)}
        self.index = BM25HF.load(index_dir, load_corpus=True)
