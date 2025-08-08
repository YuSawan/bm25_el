import logging
from argparse import ArgumentParser, Namespace

from src.dictionary import EntityDictionary
from src.retriever import BM25Retriever

logger = logging.getLogger(__name__)


def main(args: Namespace) -> None:
    dictionary = EntityDictionary(
        dictionary_path=args.dictionary_file,
    )
    bm25_retriever = BM25Retriever(
        dictionary,
        top_k=10,
        lang='en'
    )
    bm25_retriever.build_index()
    bm25_retriever.dump(args.output_dir)


def cli_main() -> None:
    parser = ArgumentParser(description="Build BM25 index for entity linking")
    parser.add_argument('--dictionary_file', '-d', type=str, required=True, help='Path to the entity dictionary file')
    parser.add_argument('--output_dir', '-o', type=str, required=True, help='Directory to save the BM25 index')
    parser.add_argument('--lang', '-l', type=str, default='en', choices=['en', 'ja'], help='Language of the dictionary')
    args = parser.parse_args()
    main(args)

if __name__ == '__main__':
    cli_main()
