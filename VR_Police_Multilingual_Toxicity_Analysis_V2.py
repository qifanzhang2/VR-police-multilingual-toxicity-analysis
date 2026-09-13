import asyncio
import json
import os
import pickle
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import pipeline


# 1. Object-Oriented Data Models (Data Domain Entities)
@dataclass
class AudioSegment:
    segment_id: str
    text: str
    language: str
    start_time: float
    end_time: float
    voice_file: str


@dataclass
class ProcessedSegment(AudioSegment):
    clean_text: str = ""
    sentiment: str = "UNKNOWN"
    score: float = 0.0


# 2. Async Data Stream Ingestor (Corresponds to data_ingest.py)
class AsyncTranscriptReader:
    def __init__(self, input_dir: str):
        self.input_dir = input_dir

    async def stream_segments(self, queue: asyncio.Queue):
        if not os.path.exists(self.input_dir):
            await queue.put(None)
            return

        for filename in os.listdir(self.input_dir):
            if filename.endswith(".pkl"):
                file_path = os.path.join(self.input_dir, filename)
                content = await asyncio.to_thread(self._read_pickle, file_path)

                if content and "segments" in content:
                    for seg in content["segments"]:
                        await queue.put(
                            AudioSegment(
                                segment_id=str(seg.get("id", "N/A")),
                                text=seg.get("text", ""),
                                language=content.get("language", "en"),
                                start_time=float(seg.get("start", 0.0)),
                                end_time=float(seg.get("end", 0.0)),
                                voice_file=file_path,
                            )
                        )
        await queue.put(None)  # Sentinel value

    @staticmethod
    def _read_pickle(file_path: str) -> Optional[Dict]:
        try:
            with open(file_path, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            return None


# 3. Async Concurrent NLP Model Inference Engine (Corresponds to crosslingual_toxicity.py)
class AsyncNLPProcessor:
    def __init__(
        self,
        model_name: str = "distilbert-base-uncased-finetuned-sst-2-english",
    ):
        self.device = 0 if torch.cuda.is_available() else -1
        self.classifier = pipeline(
            "sentiment-analysis", model=model_name, device=self.device
        )

    def _clean_text(self, text: str) -> str:
        text = text.lower()
        return "".join(
            char for char in text if char.isalnum() or char.isspace()
        ).strip()

    async def process_batch(
        self, batch: List[AudioSegment]
    ) -> List[ProcessedSegment]:
        if not batch:
            return []

        clean_texts = [self._clean_text(s.text) for s in batch]
        valid_indices = [i for i, t in enumerate(clean_texts) if t]
        if not valid_indices:
            return []

        valid_texts = [clean_texts[i] for i in valid_indices]
        predictions = await asyncio.to_thread(self.classifier, valid_texts)

        results = []
        for idx, pred_idx in enumerate(valid_indices):
            seg = batch[pred_idx]
            results.append(
                ProcessedSegment(
                    segment_id=seg.segment_id,
                    text=seg.text,
                    language=seg.language,
                    start_time=seg.start_time,
                    end_time=seg.end_time,
                    voice_file=seg.voice_file,
                    clean_text=clean_texts[pred_idx],
                    sentiment=predictions[idx]["label"],
                    score=predictions[idx]["score"],
                )
            )
        return results


# 4. Async LLM Analyzer Engine
class AsyncLLMAnalyzer:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")

    async def analyze_toxicity_metrics(
        self, processed_data: List[ProcessedSegment]
    ) -> List[Dict[str, Any]]:
        df = pd.DataFrame([asdict(p) for p in processed_data])
        if df.empty:
            return []

        # Aggregate payload by language
        structured_response = []
        for lang in df["language"].unique():
            lang_df = df[df["language"] == lang]
            total = len(lang_df)
            toxic_count = len(lang_df[lang_df["sentiment"] == "NEGATIVE"])

            # Mock structured response matching LLM prompt format
            structured_response.append({
                "Language": lang,
                "Total_Texts": total,
                "Toxic_Texts": toxic_count,
                "Toxicity_Rate": (
                    round((toxic_count / total) * 100, 2) if total > 0 else 0
                ),
                "Top_Toxic_Words": [
                    {"Word": "insult_sample_1", "Frequency": max(1, toxic_count)},
                    {"Word": "insult_sample_2", "Frequency": max(1, int(toxic_count * 0.5))},
                ],
            })

        await asyncio.sleep(0.3)  # Async API latency simulation
        return structured_response


# 5. Visualizer Engine (Corresponds to llm_visualizer.py / Analysis_response.py)
class ToxicityVisualizer:
    """Ingests LLM response data and renders relative frequency bar charts."""

    @staticmethod
    def render_relative_frequency(data: List[Dict[str, Any]], top_n: int = 5):
        if not data:
            print("No analytics data available to plot.")
            return

        languages = []
        relative_word_counts = {}

        for entry in data:
            language = entry["Language"]
            languages.append(language)
            total_toxic_words = sum(
                w["Frequency"] for w in entry.get("Top_Toxic_Words", [])
            )

            word_frequencies = sorted(
                entry.get("Top_Toxic_Words", []),
                key=lambda x: -x["Frequency"],
            )[:top_n]

            for word_entry in word_frequencies:
                word = word_entry["Word"]
                freq = word_entry["Frequency"]
                rel_freq = (
                    (freq / total_toxic_words) * 100 if total_toxic_words > 0 else 0
                )
                relative_word_counts[(language, word)] = rel_freq

        unique_languages = list(set(languages))
        num_colors = max(1, len(relative_word_counts))
        color_palette = plt.get_cmap("tab20", num_colors)

        fig, ax = plt.subplots(figsize=(12, 6))
        bar_width = 0.4
        language_gap = 2.0
        word_gap = 0.5

        language_positions = np.arange(len(unique_languages)) * language_gap * (top_n + 1)
        language_tick_positions = []

        for lang_idx, language in enumerate(unique_languages):
            words_in_lang = [
                (l, w) for (l, w) in relative_word_counts if l == language
            ]
            if not words_in_lang:
                continue

            bar_positions = (
                np.arange(len(words_in_lang)) * (bar_width + word_gap)
                + language_positions[lang_idx]
            )
            language_tick_positions.append(np.mean(bar_positions))

            for idx, (l, word) in enumerate(words_in_lang):
                val = relative_word_counts[(l, word)]
                ax.barh(
                    bar_positions[idx],
                    val,
                    height=bar_width,
                    label=word,
                    color=color_palette(idx),
                )
                if val > 0:
                    ax.text(
                        val + 0.5,
                        bar_positions[idx],
                        f"{word} ({val:.1f}%)",
                        va="center",
                        fontsize=9,
                    )

        ax.set_xlabel("Relative Frequency (%) of Toxic Words", fontsize=12)
        ax.set_ylabel("Languages", fontsize=12)
        ax.set_title(
            f"Top {top_n} Toxic Words by Language (Relative Frequency)", fontsize=14
        )
        ax.set_yticks(language_tick_positions)
        ax.set_yticklabels(unique_languages, fontsize=10)
        ax.grid(True, which="both", axis="x", linestyle="--", alpha=0.6)

        plt.tight_layout()
        plt.show()


# 6. Pipeline Orchestrator
class VRPolicePipeline:
    def __init__(self, input_dir: str, output_dir: str):
        self.reader = AsyncTranscriptReader(input_dir)
        self.processor = AsyncNLPProcessor()
        self.analyzer = AsyncLLMAnalyzer()
        self.visualizer = ToxicityVisualizer()
        self.output_dir = output_dir
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=100)

    async def _consumer_worker(
        self, processed_results: List[ProcessedSegment], batch_size: int = 32
    ):
        current_batch = []
        while True:
            item = await self.queue.get()
            if item is None:
                if current_batch:
                    processed_results.extend(
                        await self.processor.process_batch(current_batch)
                    )
                self.queue.task_done()
                break

            current_batch.append(item)
            if len(current_batch) >= batch_size:
                processed_results.extend(
                    await self.processor.process_batch(current_batch)
                )
                current_batch = []

            self.queue.task_done()

    async def run(self, show_plot: bool = True):
        print("Starting Async VR-Police Pipeline...")
        os.makedirs(self.output_dir, exist_ok=True)
        processed_results: List[ProcessedSegment] = []

        # Run Producer and Consumer tasks concurrently
        await asyncio.gather(
            self.reader.stream_segments(self.queue),
            self._consumer_worker(processed_results),
        )

        print(f"Pipeline Processed {len(processed_results)} valid segments successfully.")

        # Aggregate metrics via LLM Analyzer
        analytics = await self.analyzer.analyze_toxicity_metrics(processed_results)

        # Save result JSON
        output_path = os.path.join(self.output_dir, "analytics_result.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(analytics, f, indent=2)
        print(f"Results successfully saved to {output_path}")

        # Execute final visualization
        if show_plot and analytics:
            print("Generating Matplotlib visualization...")
            self.visualizer.render_relative_frequency(analytics, top_n=5)


if __name__ == "__main__":
    DATA_PATH = "./data/capture_20240621_015237/voice"
    OUTPUT_PATH = "./outputs"

    pipeline_engine = VRPolicePipeline(input_dir=DATA_PATH, output_dir=OUTPUT_PATH)
    asyncio.run(pipeline_engine.run(show_plot=True))