import logging
import os
from argparse import ArgumentParser, Namespace

from datasets import Dataset

from src.dataset import read_dataset
from src.dictionary import EntityDictionary
from src.retriever import BM25Retriever

logger = logging.getLogger(__name__)


def evaluate(
        dataset: Dataset,
        dictionary: EntityDictionary,
        bm25_retriever: BM25Retriever,
        n_threads: int
    ) -> dict[str, float]:
    queries, labels = [], []
    for data in dataset:
        for example in data["examples"]:
            text = example["text"]
            for ent in example["entities"]:
                queries.append(text[ent["start"]: ent["end"]])
                labels.append(ent['label'])
    _, results = bm25_retriever.search_knn(queries, top_k=100, n_threads=n_threads)

    tp_1, tp_10, tp_50, tp_100, reciprocal_rank = 0,  0, 0, 0, 0.
    true = results.shape[0]
    for i in range(results.shape[0]):
        indices = [dictionary[j].id for j in results[i].tolist()]
        for label in labels[i]:
            best_rank = 0
            if label in indices:
                rank = indices.index(label) + 1
                if best_rank == 0 or rank < best_rank:
                    best_rank = rank
            if best_rank > 0:
                if best_rank == 1:
                    tp_1 += 1
                if best_rank <= 10:
                    tp_10 += 1
                if best_rank <= 50:
                    tp_50 += 1
                if best_rank <= 100:
                    tp_100 += 1
                reciprocal_rank += 1 / best_rank
                break


    r_1 = tp_1 / true if true > 0 else 0.
    r_10 = tp_10 / true if true > 0 else 0.
    r_50 = tp_50 / true if true > 0 else 0.
    r_100 = tp_100 / true if true > 0 else 0.
    mrr = reciprocal_rank / true if true > 0. else 0.

    return {'R@1': r_1, 'R@10': r_10, 'R@50': r_50, 'R@100': r_100, 'MRR': mrr}


def main(args: Namespace) -> None:
    os.makedirs(args.output_dir, exist_ok=True)
    dictionary = EntityDictionary(dictionary_path=args.dictionary_path)
    test_dataset = read_dataset(test_file=args.input_path)['test']
    bm25_retriever = BM25Retriever(dictionary, lang=args.lang)
    bm25_retriever.deserialize_from(args.retriever_dir)
    results = evaluate(test_dataset, dictionary, bm25_retriever, n_threads=args.num_workers)
    print(results)


def cli_main() -> None:
    parser = ArgumentParser(description="Build BM25 index for entity linking")
    parser.add_argument('--input_path', '-i', type=str, required=True, help='Path to the input file')
    parser.add_argument('--dictionary_path', '-d', type=str, required=True, help='Path to the dictionary file')
    parser.add_argument('--output_dir', '-o', type=str, required=True, )
    parser.add_argument('--retriever_dir', '-r', type=str, required=True, help='Directory containing the BM25 index')
    parser.add_argument('--lang', '-l', type=str, default='en', choices=['en', 'ja'], help='Language of the dictionary')
    parser.add_argument('--num_workers', '-n', type=int, default=4, help='Number of workers for data loading')
    args = parser.parse_args()
    main(args)

if __name__ == '__main__':
    cli_main()
