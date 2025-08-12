import json
import logging
import os
from argparse import ArgumentParser, Namespace

from datasets import Dataset

from src.dataset import read_dataset
from src.dictionary import EntityDictionary
from src.retriever import BM25Retriever

logger = logging.getLogger(__name__)


def add_candidate_ids(dataset: Dataset, candidate_ids: list[list[str]], hard_negative_ids: list[list[str]]) -> list[dict]:
    added_dataset = []
    for data in dataset:
        examples = {"id": data["id"], "examples": []}
        for example in data["examples"]:
            entities = example["entities"]
            example = {"id": example["id"], "text": example["text"], "entities": []}
            for entity in entities:
                candidates = candidate_ids.pop(0)
                hard_negatives = hard_negative_ids.pop(0)
                example["entities"].append({
                    "start": entity["start"],
                    "end": entity["end"],
                    "label": entity["label"],
                    "title": entity["title"],
                    "text": entity["text"],
                    "candidates": candidates,
                    "hard_negatives": hard_negatives
                })
            examples["examples"].append(example)
        added_dataset.append(examples)
    assert not candidate_ids
    return added_dataset


def write_jsonl(dataset: list[dict], output_path: str) -> None:
    """
    Write a dataset to a JSONL file.

    Args:
        dataset (list[dict]): The dataset to write.
        output_path (str): The path to the output JSONL file.
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        for data in dataset:
            f.write(json.dumps(data, ensure_ascii=False) + '\n')


def main(args: Namespace) -> None:
    os.makedirs(args.output_dir, exist_ok=True)
    dictionary = EntityDictionary(dictionary_path=args.dictionary_path)
    for filename in args.input_file:
        print(filename)
        raw_dataset = read_dataset(train_file=filename)['train']
        bm25_retriever = BM25Retriever(dictionary, lang=args.lang)
        bm25_retriever.deserialize_from(args.retriever_dir)
        candidate_ids, hard_negatives = bm25_retriever.get_hard_negatives(raw_dataset, top_k=args.top_k, n_threads=args.num_workers)
        train_data = add_candidate_ids(raw_dataset, candidate_ids, hard_negatives)
        write_jsonl(train_data, os.path.join(args.output_dir, os.path.basename(filename).replace('.jsonl', '_candidates.jsonl')))

def cli_main() -> None:
    parser = ArgumentParser(description="Build BM25 index for entity linking")
    parser.add_argument('--input_file', '-i', nargs="*", required=True, help='Path to the input file')
    parser.add_argument('--dictionary_path', '-d', type=str, required=True, help='Path to the dictionary file')
    parser.add_argument('--output_dir', '-o', type=str, required=True, help='Directory to save the output files')
    parser.add_argument('--retriever_dir', '-r', type=str, required=True, help='Directory containing the BM25 index')
    parser.add_argument('--top_k', '-k', type=int, default=10, help='Number of candidates to retrieve')
    parser.add_argument('--lang', '-l', type=str, default='en', choices=['en', 'ja'], help='Language of the dictionary')
    parser.add_argument('--num_workers', '-n', type=int, default=4, help='Number of workers for data loading')
    args = parser.parse_args()
    main(args)

if __name__ == '__main__':
    cli_main()
