import asyncio
from pathlib import Path

from app.services.ingestion_service import ingest_pdf

PROJECT_ROOT = Path(__file__).resolve().parent

PDF_PATH = (
    PROJECT_ROOT / "documents" / "sample_policies" / "employee_hr_policy_handbook.pdf"
)


async def main():
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"HR policy handbook not found: {PDF_PATH}")

    print("Starting HR policy handbook ingestion...")
    print(f"Document: {PDF_PATH.name}")

    result = await ingest_pdf(PDF_PATH)

    print("\n--- INGESTION SUMMARY ---")

    for key, value in result.items():
        print(f"{key}: {value}")

    print("--- INGESTION COMPLETED ---")


if __name__ == "__main__":
    asyncio.run(main())
