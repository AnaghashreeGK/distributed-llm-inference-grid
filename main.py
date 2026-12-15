import argparse
from cuda_kernels.batch_aligner import run_batch_alignment
from c_indexing.quality_stats import summarize_variants


def main() -> None:
    parser = argparse.ArgumentParser(description="CUDA-Accelerated Genomic Sequence Aligner CLI")
    parser.add_argument("--ref-name", default="chr1", help="Reference contig identifier")
    args = parser.parse_args()

    reference = "ACGTGATTACAGCTAGCTAGCATCGGATTACAGCT"
    reads = {
        "read_001": "GATTACA",
        "read_002": "GCTAGCT",
    }

    sam_report = run_batch_alignment(reference, reads, ref_name=args.ref_name)
    sample_variants = [
        {"pos": 100, "ref": "A", "alt": "G", "score": 20},
        {"pos": 200, "ref": "A", "alt": "T", "score": 15},
    ]
    qc_metrics = summarize_variants(sample_variants, min_qual=10)

    print("=== SAM v1.6 Alignment Output ===")
    print(sam_report.strip())
    print("\n=== Variant QC Summary ===")
    print(qc_metrics)


if __name__ == "__main__":
    main()
