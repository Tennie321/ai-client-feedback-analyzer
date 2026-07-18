#!/usr/bin/env python3
"""
AI Agency Client Feedback & Sentiment Analyzer
================================================
Zero-dependency CLI tool that analyzes client feedback text.
Extracts sentiment scores, key themes, action items, and
generates a professional summary report.

Usage:
  python3 feedback_analyzer.py feedback.json
  python3 feedback_analyzer.py "text input" --text
  python3 feedback_analyzer.py --bulk ./feedback_folder/

Input formats:
  - Single JSON file with array of feedback objects
  - Raw text via --text flag
  - Folder of .txt/.md files via --bulk
  - CSV with columns: date, client, source, text, rating

Output:
  - Console summary with sentiment breakdown
  - Optional JSON report (--report report.json)
  - Optional Markdown report (--md report.md)
  - Optional HTML dashboard (--html dashboard.html)

Pricing: Standalone $14 | Bundle $37 | Agency $97
"""

import json
import csv
import os
import sys
import re
import argparse
from datetime import datetime
from pathlib import Path
from collections import Counter, defaultdict


# ── Sentiment Lexicon (built-in, zero dependencies) ──────────────────────

POSITIVE_WORDS = {
    # Satisfaction & Delight
    "excellent", "amazing", "fantastic", "outstanding", "exceptional",
    "phenomenal", "remarkable", "superb", "brilliant", "magnificent",
    "wonderful", "marvelous", "splendid", "terrific", "fabulous",
    "incredible", "impressive", "extraordinary", "perfect", "flawless",
    "pleased", "delighted", "thrilled", "grateful", "thankful",
    "happy", "glad", "satisfied", "content", "fulfilled",
    "love", "awesome", "great", "good", "nice",
    # Results
    "increased", "improved", "grew", "boosted", "optimized",
    "streamlined", "automated", "transformed", "scaled", "accelerated",
    "effective", "efficient", "profitable", "productive", "valuable",
    "helpful", "useful", "beneficial", "positive", "successful",
    # Relationship
    "responsive", "proactive", "attentive", "reliable", "dependable",
    "professional", "knowledgeable", "skilled", "expert", "talented",
    "dedicated", "committed", "trustworthy", "transparent", "collaborative",
    "partnership", "teamwork", "aligned", "communicative", "clear",
    # Growth
    "breakthrough", "game-changer", "industry-leading", "cutting-edge",
    "innovative", "forward-thinking", "strategic", "visionary", "impactful",
    "significant", "substantial", "notable", "measurable", "consistent",
}

NEGATIVE_WORDS = {
    # Dissatisfaction
    "terrible", "horrible", "awful", "dreadful", "abysmal",
    "atrocious", "appalling", "deplorable", "horrendous", "disgusting",
    "poor", "bad", "worst", "inferior", "subpar",
    "unsatisfactory", "disappointing", "frustrating", "annoying", "irritating",
    "unhappy", "dissatisfied", "displeased", "upset", "angry",
    "furious", "livid", "frustrated", "exasperated", "fed up",
    # Problems
    "failed", "broken", "buggy", "glitchy", "unreliable",
    "slow", "delayed", "missed", "wrong", "incorrect",
    "inaccurate", "error", "mistake", "oversight", "negligence",
    "waste", "useless", "pointless", "ineffective", "inefficient",
    "costly", "expensive", "overpriced", "overcharged", "hidden",
    # Communication
    "unresponsive", "ignored", "ghosted", "neglected", "abandoned",
    "confusing", "unclear", "vague", "ambiguous", "misleading",
    "unprofessional", "sloppy", "careless", "disorganized", "chaotic",
    "rude", "dismissive", "condescending", "arrogant", "inflexible",
    # Results
    "declined", "dropped", "decreased", "worsened", "deteriorated",
    "stagnant", "plateaued", "stalled", "regressed", "lost",
    "issue", "problem", "concern", "complaint", "grievance",
    "unacceptable", "unbearable", "intolerable", "insufferable", "intolerable",
}

INTENSIFIERS = {
    "very", "extremely", "incredibly", "exceptionally", "remarkably",
    "particularly", "especially", "highly", "deeply", "profoundly",
    "absolutely", "completely", "totally", "utterly", "thoroughly",
}

NEGATORS = {
    "not", "no", "never", "neither", "nor", "none",
    "nobody", "nothing", "nowhere", "hardly", "barely", "scarcely",
    "doesn't", "don't", "didn't", "wasn't", "weren't", "won't",
    "wouldn't", "couldn't", "shouldn't", "isn't", "aren't", "haven't",
    "hasn't", "hadn't", "can't", "cannot", "mustn't", "needn't",
}

THEME_KEYWORDS = {
    "communication": [
        "communicat", "respond", "reply", "update", "check-in",
        "meeting", "call", "email", "message", "slack",
        "report", "dashboard", "transparen", "availability",
    ],
    "quality": [
        "quality", "standard", "accuracy", "precision", "detail",
        "polish", "refinement", "excellence", "craftsmanship",
        "thorough", "comprehensive", "rigorous",
    ],
    "timeliness": [
        "deadline", "on time", "late", "delay", "ahead of schedule",
        "punctual", "prompt", "quick", "fast", "turnaround",
        "speed", "efficiency", "overtime", "rush",
    ],
    "results_roi": [
        "roi", "result", "metric", "kpi", "conversion",
        "revenue", "growth", "traffic", "lead", "sales",
        "performance", "outcome", "impact", "improvement",
    ],
    "relationship": [
        "partnership", "trust", "relationship", "rapport", "working with",
        "team", "collaboration", "alignment", "synergy",
    ],
    "pricing_value": [
        "price", "cost", "value", "worth", "budget",
        "affordable", "expensive", "overpriced", "investment",
        "billing", "invoice", "rate", "retainer",
    ],
    "support_service": [
        "support", "help", "assist", "guidance", "training",
        "onboarding", "implementation", "setup", "configuration",
        "documentation", "resource", "materials",
    ],
    "innovation": [
        "innovation", "creative", "new", "fresh", "modern",
        "trend", "ahead", "forward", "evolve", "adapt",
    ],
    "onboarding": [
        "onboarding", "kickoff", "start", "beginning", "initial",
        "transition", "ramp up", "setup", "orientation",
    ],
}


# ── Core Analysis Engine ──────────────────────────────────────────────────

class FeedbackAnalyzer:
    """Analyze client feedback text and produce structured insights."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.feedbacks = []
        self.results = []

    def load_file(self, filepath):
        """Load feedback data from JSON, CSV, or text file."""
        path = Path(filepath)
        ext = path.suffix.lower()

        if ext == ".json":
            return self._load_json(path)
        elif ext == ".csv":
            return self._load_csv(path)
        elif ext in (".txt", ".md"):
            return self._load_text_file(path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

    def _load_json(self, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = [data]
        for item in data:
            text = item.get("text", item.get("feedback", item.get("comment", "")))
            if not text and "content" in item:
                text = item["content"]
            feedback = {
                "date": item.get("date", item.get("created_at", "")),
                "client": item.get("client", item.get("client_name", item.get("name", "Unknown"))),
                "source": item.get("source", item.get("channel", "direct")),
                "text": text,
                "rating": item.get("rating", item.get("score", 0)),
            }
            if feedback["text"]:
                self.feedbacks.append(feedback)
        return len(self.feedbacks)

    def _load_csv(self, path):
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                text = row.get("text", row.get("feedback", row.get("comment", "")))
                feedback = {
                    "date": row.get("date", ""),
                    "client": row.get("client", row.get("client_name", "Unknown")),
                    "source": row.get("source", row.get("channel", "direct")),
                    "text": text,
                    "rating": int(row.get("rating", row.get("score", 0))) if row.get("rating") or row.get("score") else 0,
                }
                if feedback["text"]:
                    self.feedbacks.append(feedback)
        return len(self.feedbacks)

    def _load_text_file(self, path):
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()
        if text:
            self.feedbacks.append({
                "date": "",
                "client": path.stem,
                "source": "text_file",
                "text": text,
                "rating": 0,
            })
        return 1 if text else 0

    def add_text(self, text, client="Direct Input", source="manual", rating=0):
        """Add a single feedback entry from raw text."""
        self.feedbacks.append({
            "date": datetime.now().strftime("%Y-%m-%d"),
            "client": client,
            "source": source,
            "text": text,
            "rating": rating,
        })
        return 1

    def load_folder(self, folder_path):
        """Load all .txt and .md files from a folder."""
        path = Path(folder_path)
        count = 0
        for ext in ("*.txt", "*.md"):
            for file in path.glob(ext):
                try:
                    count += self.load_file(str(file))
                except Exception as e:
                    print(f"  ⚠  Skipped {file.name}: {e}")
        return count

    def analyze(self):
        """Run sentiment and theme analysis on all loaded feedback."""
        self.results = []
        for fb in self.feedbacks:
            result = self._analyze_single(fb)
            self.results.append(result)
        return self.results

    def _tokenize(self, text):
        """Split text into lowercase words."""
        return re.findall(r"[a-zA-Z']+(?:'[a-zA-Z]+)?", text.lower())

    def _analyze_single(self, feedback):
        """Analyze a single feedback entry."""
        text = feedback["text"]
        tokens = self._tokenize(text)
        sentences = re.split(r'[.!?]+', text)

        # Sentiment scoring
        pos_score = 0
        neg_score = 0
        pos_matches = []
        neg_matches = []

        negated = False
        for i, token in enumerate(tokens):
            if token in NEGATORS:
                negated = True
                continue

            intensity = 1.0
            # Check previous token for intensifier
            if i > 0 and tokens[i-1] in INTENSIFIERS:
                intensity = 1.5
            # Check next token for intensifier
            if i < len(tokens) - 1 and tokens[i+1] in INTENSIFIERS:
                intensity = 1.5

            if token in POSITIVE_WORDS:
                if negated:
                    neg_score += 0.5 * intensity
                    neg_matches.append(token)
                else:
                    pos_score += 1.0 * intensity
                    pos_matches.append(token)
            elif token in NEGATIVE_WORDS:
                if negated:
                    pos_score += 0.5 * intensity
                    pos_matches.append(token)
                else:
                    neg_score += 1.0 * intensity
                    neg_matches.append(token)

            negated = False

        net_score = pos_score - neg_score
        total = pos_score + neg_score
        if total > 0:
            normalized = net_score / total
        else:
            normalized = 0.0

        # Determine sentiment
        if normalized > 0.15:
            sentiment = "positive"
        elif normalized < -0.15:
            sentiment = "negative"
        else:
            sentiment = "neutral"

        # Confidence
        confidence = min(1.0, total / 20.0)

        # Theme detection
        themes = set()
        for theme, keywords in THEME_KEYWORDS.items():
            for kw in keywords:
                if kw.lower() in text.lower():
                    themes.add(theme)
                    break

        # Extract time references
        time_refs = self._extract_time_references(text)

        # Extract action items
        action_items = self._extract_action_items(text)

        # Urgency detection
        urgency = self._detect_urgency(text)

        return {
            "date": feedback["date"],
            "client": feedback["client"],
            "source": feedback["source"],
            "text": text,
            "rating": feedback["rating"],
            "sentiment": sentiment,
            "sentiment_score": round(normalized, 3),
            "confidence": round(confidence, 3),
            "pos_score": round(pos_score, 1),
            "neg_score": round(neg_score, 1),
            "top_positive": sorted(set(pos_matches), key=lambda w: pos_matches.count(w), reverse=True)[:5],
            "top_negative": sorted(set(neg_matches), key=lambda w: neg_matches.count(w), reverse=True)[:5],
            "themes": list(themes),
            "time_references": time_refs,
            "action_items": action_items,
            "urgency": urgency,
        }

    def _extract_time_references(self, text):
        """Extract time-related phrases."""
        patterns = [
            r"(?:for|in|over|past|last|next|this)\s+(?:the\s+)?(\d+\s*(?:day|week|month|quarter|year)s?)",
            r"(?:since|for)\s+(\w+\s+\d{4})",
            r"(january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{4}",
        ]
        refs = []
        for p in patterns:
            refs.extend(re.findall(p, text, re.IGNORECASE))
        return refs

    def _extract_action_items(self, text):
        """Extract action items and requests from feedback."""
        patterns = [
            r"(?:we\s+(?:need|would\s+like|expect|require|want|request))\s+(.+?)(?:[.!]|$)",
            r"(?:please|kindly)\s+(.+?)(?:[.!]|$)",
            r"(?:i\s+(?:need|want|would\s+like|expect|request))\s+(.+?)(?:[.!]|$)",
            r"(?:action\s*(?:item|required):?)\s*(.+?)(?:[.!]|$)",
            r"(?:next\s+steps?:?)\s*(.+?)(?:[.!]|$)",
        ]
        items = []
        for p in patterns:
            matches = re.findall(p, text, re.IGNORECASE)
            items.extend([m.strip() for m in matches if len(m.strip()) > 5])
        return items[:10]

    def _detect_urgency(self, text):
        """Detect urgency level in feedback."""
        urgent_words = [
            "urgent", "asap", "immediately", "emergency", "critical",
            "pressing", "time-sensitive", "deadline", "overdue",
            "ASAP", "URGENT", "right away", "soon",
        ]
        score = 0
        for word in urgent_words:
            if word.lower() in text.lower():
                score += 1
        if score >= 3:
            return "high"
        elif score >= 1:
            return "medium"
        return "low"


# ── Report Generation ─────────────────────────────────────────────────────

def generate_summary(results):
    """Generate aggregate summary statistics."""
    if not results:
        return {"error": "No results to summarize"}

    total = len(results)
    positive = sum(1 for r in results if r["sentiment"] == "positive")
    negative = sum(1 for r in results if r["sentiment"] == "negative")
    neutral = sum(1 for r in results if r["sentiment"] == "neutral")

    avg_score = sum(r["sentiment_score"] for r in results) / total if total else 0

    # Theme frequency
    theme_counter = Counter()
    for r in results:
        for t in r["themes"]:
            theme_counter[t] += 1

    # Top clients by sentiment
    client_scores = defaultdict(list)
    for r in results:
        client_scores[r["client"]].append(r["sentiment_score"])

    top_clients = sorted(
        [(c, round(sum(s)/len(s), 3), len(s)) for c, s in client_scores.items()],
        key=lambda x: x[1],
        reverse=True
    )

    # All action items
    all_actions = []
    for r in results:
        all_actions.extend(r["action_items"])

    # Urgency distribution
    urgency_dist = Counter(r["urgency"] for r in results)

    # Word frequency (excluding stopwords)
    word_freq = Counter()
    stopwords = {"the", "a", "an", "and", "or", "in", "on", "at", "to", "for",
                 "of", "with", "by", "from", "is", "are", "was", "were", "be",
                 "been", "being", "have", "has", "had", "do", "does", "did",
                 "will", "would", "can", "could", "shall", "should", "may",
                 "might", "i", "we", "you", "they", "he", "she", "it",
                 "this", "that", "these", "those", "my", "our", "your",
                 "their", "its", "his", "her", "its", "more", "very", "all",
                 "some", "any", "each", "every", "both", "no", "not", "just"}
    for r in results:
        tokens = re.findall(r"[a-zA-Z]{4,}", r["text"].lower())
        word_freq.update(t for t in tokens if t not in stopwords)

    return {
        "total_feedbacks": total,
        "positive_count": positive,
        "negative_count": negative,
        "neutral_count": neutral,
        "positive_pct": round(positive / total * 100, 1) if total else 0,
        "negative_pct": round(negative / total * 100, 1) if total else 0,
        "neutral_pct": round(neutral / total * 100, 1) if total else 0,
        "avg_sentiment_score": round(avg_score, 3),
        "overall_sentiment": "positive" if avg_score > 0.15 else "negative" if avg_score < -0.15 else "neutral",
        "top_themes": [{"theme": t, "count": c, "pct": round(c/total*100, 1)}
                       for t, c in theme_counter.most_common(10)],
        "top_clients": [{"client": c, "avg_score": s, "feedbacks": n}
                        for c, s, n in top_clients[:10]],
        "action_items": all_actions[:20],
        "urgency_distribution": dict(urgency_dist),
        "top_words": [{"word": w, "count": c} for w, c in word_freq.most_common(20)],
    }


def generate_markdown_report(results, summary):
    """Generate a formatted Markdown report."""
    lines = []
    lines.append("# Client Feedback & Sentiment Analysis Report")
    lines.append(f"\n**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"**Feedbacks Analyzed:** {summary['total_feedbacks']}")
    lines.append("")

    # Overview section
    lines.append("## 📊 Sentiment Overview")
    lines.append(f"\n**Overall Sentiment:** {summary['overall_sentiment'].upper()}")
    lines.append(f"**Average Sentiment Score:** {summary['avg_sentiment_score']:+.3f}")
    lines.append(f"\n| Category | Count | Percentage |")
    lines.append(f"|----------|-------|------------|")
    lines.append(f"| 😊 Positive | {summary['positive_count']} | {summary['positive_pct']}% |")
    lines.append(f"| 😐 Neutral  | {summary['neutral_count']} | {summary['neutral_pct']}% |")
    lines.append(f"| 😞 Negative | {summary['negative_count']} | {summary['negative_pct']}% |")
    lines.append("")

    # Theme breakdown
    lines.append("\n## 🏷️ Key Themes")
    lines.append(f"\n| Theme | Mentions | Frequency |")
    lines.append(f"|-------|----------|-----------|")
    for t in summary["top_themes"]:
        bars = "█" * max(1, int(t["pct"] / 5))
        lines.append(f"| {t['theme'].replace('_', ' ').title()} | {t['count']} | {bars} {t['pct']}% |")

    # Urgency
    lines.append("\n## ⚡ Urgency Distribution")
    lines.append(f"\n| Level | Count |")
    lines.append(f"|-------|-------|")
    for level in ["high", "medium", "low"]:
        lines.append(f"| {level.title()} | {summary['urgency_distribution'].get(level, 0)} |")

    # Top clients
    if summary["top_clients"]:
        lines.append("\n## 👤 Top Clients by Sentiment")
        lines.append(f"\n| Client | Avg Score | Feedbacks |")
        lines.append(f"|--------|-----------|-----------|")
        for c in summary["top_clients"]:
            lines.append(f"| {c['client']} | {c['avg_score']:+.3f} | {c['feedbacks']} |")

    # Action items
    if summary["action_items"]:
        lines.append("\n## ✅ Action Items & Requests")
        for i, item in enumerate(summary["action_items"], 1):
            lines.append(f"\n  {i}. {item}")

    # Top words
    if summary["top_words"]:
        lines.append("\n## 📝 Top Keywords")
        lines.append("| Word | Frequency |")
        lines.append("|------|-----------|")
        for w in summary["top_words"][:15]:
            lines.append(f"| {w['word']} | {w['count']} |")

    # Individual feedbacks
    lines.append("\n---\n## 📋 Individual Feedback Analysis")
    for i, r in enumerate(results, 1):
        sentiment_emoji = {"positive": "😊", "negative": "😞", "neutral": "😐"}
        emoji = sentiment_emoji.get(r["sentiment"], "😐")
        lines.append(f"\n### {i}. {r['client']} ({r['date'] or 'No date'}) {emoji}")
        lines.append(f"\n- **Sentiment:** {r['sentiment'].title()} (Score: {r['sentiment_score']:+.3f}, Confidence: {r['confidence']:.0%})")
        lines.append(f"- **Source:** {r['source']}")
        if r["themes"]:
            lines.append(f"- **Themes:** {', '.join(t.replace('_', ' ').title() for t in r['themes'])}")
        if r["rating"]:
            lines.append(f"- **Rating:** {r['rating']}/5")
        if r["urgency"] != "low":
            lines.append(f"- **⚠️ Urgency:** {r['urgency'].title()}")
        lines.append(f"\n> {r['text'][:500]}{'...' if len(r['text']) > 500 else ''}")

    lines.append("\n---\n*Report generated by AI Agency Client Feedback & Sentiment Analyzer*")
    lines.append("*AI Revenue Toolkit — https://tennie321.github.io/ai-revenue-toolkit/*")
    return "\n".join(lines)


def generate_html_dashboard(results, summary):
    """Generate a self-contained HTML dashboard."""
    # Build theme bars
    theme_bars = ""
    for t in summary["top_themes"]:
        pct = t["pct"]
        color = "#10b981" if t["theme"] not in ("pricing_value", "support_service") else "#f59e0b"
        theme_bars += f"""
        <div class="theme-row">
            <span class="theme-label">{t['theme'].replace('_', ' ').title()}</span>
            <div class="bar-bg"><div class="bar-fill" style="width:{pct}%;background:{color}"></div></div>
            <span class="theme-pct">{pct}%</span>
        </div>"""

    # Urgency bars
    high = summary['urgency_distribution'].get('high', 0)
    med = summary['urgency_distribution'].get('medium', 0)
    low = summary['urgency_distribution'].get('low', 0)
    total_u = max(high + med + low, 1)

    # Individual results
    rows = ""
    for r in results:
        emoji = {"positive": "😊", "negative": "😞", "neutral": "😐"}
        score_color = "#10b981" if r["sentiment"] == "positive" else "#ef4444" if r["sentiment"] == "negative" else "#f59e0b"
        themes_str = ', '.join(t.replace('_', ' ').title() for t in r["themes"][:3])
        rows += f"""
        <tr>
            <td>{r['client'][:25]}</td>
            <td>{r['date'][:12]}</td>
            <td style="color:{score_color};font-weight:600">{emoji.get(r['sentiment'], '😐')} {r['sentiment_score']:+.2f}</td>
            <td style="font-size:0.85em">{themes_str[:40]}</td>
            <td style="font-size:0.85em;max-width:300px;overflow:hidden">{r['text'][:60]}{'...' if len(r['text']) > 60 else ''}</td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Client Feedback Sentiment Dashboard</title>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
       background: #0f172a; color: #e2e8f0; padding: 20px; }}
.container {{ max-width: 1200px; margin: 0 auto; }}
h1 {{ font-size: 1.8rem; margin-bottom: 8px;
     background: linear-gradient(135deg, #60a5fa, #a78bfa, #f472b6);
     -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
h2 {{ font-size: 1.2rem; color: #94a3b8; margin: 24px 0 12px; }}
.subtitle {{ color: #94a3b8; margin-bottom: 24px; }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 24px; }}
.kpi {{ background: #1e293b; border-radius: 12px; padding: 20px; text-align: center; }}
.kpi .value {{ font-size: 2rem; font-weight: 700; }}
.kpi .label {{ color: #94a3b8; font-size: 0.85rem; margin-top: 4px; }}
.positive .value {{ color: #10b981; }}
.negative .value {{ color: #ef4444; }}
.neutral .value {{ color: #f59e0b; }}
.cards {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 24px; }}
@media(max-width:768px) {{ .cards {{ grid-template-columns: 1fr; }} }}
.card {{ background: #1e293b; border-radius: 12px; padding: 20px; }}
.theme-row {{ display: flex; align-items: center; gap: 12px; margin: 6px 0; }}
.theme-label {{ width: 130px; font-size: 0.85rem; }}
.bar-bg {{ flex: 1; height: 20px; background: #334155; border-radius: 10px; overflow: hidden; }}
.bar-fill {{ height: 100%; border-radius: 10px; transition: width 0.5s; }}
.theme-pct {{ width: 40px; text-align: right; font-size: 0.85rem; color: #94a3b8; }}
table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 12px; overflow: hidden; }}
th {{ background: #334155; padding: 10px 12px; text-align: left; font-size: 0.8rem; color: #94a3b8; }}
td {{ padding: 10px 12px; border-top: 1px solid #334155; font-size: 0.85rem; }}
tr:hover {{ background: #1a2332; }}
.word-cloud {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.word-cloud span {{ background: #334155; padding: 4px 10px; border-radius: 16px; font-size: 0.8rem; }}
.footer {{ margin-top: 24px; text-align: center; color: #475569; font-size: 0.8rem; }}
.urgency-row {{ display: flex; align-items: center; gap: 12px; margin: 6px 0; }}
.urgency-label {{ width: 80px; }}
.urgency-bg {{ flex: 1; height: 20px; background: #334155; border-radius: 10px; overflow: hidden; }}
.urgency-fill {{ height: 100%; border-radius: 10px; }}
</style>
</head>
<body>
<div class="container">
<h1>📊 Client Feedback Sentiment Dashboard</h1>
<p class="subtitle">{summary['total_feedbacks']} feedbacks analyzed • {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>

<div class="kpi-grid">
    <div class="kpi positive"><div class="value">{summary['positive_count']}</div><div class="label">😊 Positive</div></div>
    <div class="kpi neutral"><div class="value">{summary['neutral_count']}</div><div class="label">😐 Neutral</div></div>
    <div class="kpi negative"><div class="value">{summary['negative_count']}</div><div class="label">😞 Negative</div></div>
    <div class="kpi"><div class="value" style="color:{'#10b981' if summary['avg_sentiment_score'] > 0 else '#ef4444'}">{summary['avg_sentiment_score']:+.2f}</div><div class="label">Avg Sentiment Score</div></div>
</div>

<div class="cards">
    <div class="card">
        <h2>🏷️ Key Themes</h2>
        {theme_bars}
    </div>
    <div class="card">
        <h2>⚡ Urgency</h2>
        <div class="urgency-row"><span class="urgency-label">High</span><div class="urgency-bg"><div class="urgency-fill" style="width:{high/total_u*100}%;background:#ef4444"></div></div><span>{high}</span></div>
        <div class="urgency-row"><span class="urgency-label">Medium</span><div class="urgency-bg"><div class="urgency-fill" style="width:{med/total_u*100}%;background:#f59e0b"></div></div><span>{med}</span></div>
        <div class="urgency-row"><span class="urgency-label">Low</span><div class="urgency-bg"><div class="urgency-fill" style="width:{low/total_u*100}%;background:#10b981"></div></div><span>{low}</span></div>
        <h2 style="margin-top:20px">📝 Top Keywords</h2>
        <div class="word-cloud">
            {"".join(f'<span style="font-size:{max(0.7, min(1.5, 0.8 + w["count"]/summary["total_feedbacks"]/2))}rem">{w["word"]}</span>' for w in summary["top_words"][:20])}
        </div>
    </div>
</div>

<h2 style="margin-top:12px">📋 All Feedback</h2>
<div style="overflow-x:auto">
<table>
<tr><th>Client</th><th>Date</th><th>Sentiment</th><th>Themes</th><th>Text (preview)</th></tr>
{rows}
</table>
</div>

<div class="footer">
<p>AI Agency Client Feedback & Sentiment Analyzer • AI Revenue Toolkit</p>
<p><a href="https://tennie321.github.io/ai-revenue-toolkit/" style="color:#60a5fa">https://tennie321.github.io/ai-revenue-toolkit/</a></p>
</div>
</div>
</body>
</html>"""
    return html


# ── Sample Data Generation ────────────────────────────────────────────────

def generate_sample_data(count=15):
    """Generate sample client feedback for testing."""
    samples = [
        # Positive
        {"text": "The team has been absolutely incredible to work with. Our pipeline grew 40% in the first quarter and their strategic insights have been game-changing. Communication is always clear and proactive.",
         "client": "Acme Corp", "source": "quarterly_review", "rating": 5},
        {"text": "Excellent results this quarter. The automation workflow they built saved us 20 hours per week. Very impressed with the quality and speed of delivery.",
         "client": "TechStart Inc", "source": "survey", "rating": 5},
        {"text": "We've seen remarkable improvement in our lead generation since partnering with them. The team is knowledgeable, responsive, and truly cares about our success.",
         "client": "GrowthLab", "source": "email", "rating": 4},
        {"text": "Outstanding work on the website redesign. Traffic is up 75% and conversions improved significantly. Their design team is incredibly talented.",
         "client": "BrightPath Media", "source": "testimonial", "rating": 5},
        {"text": "Very pleased with the onboarding process. The documentation was thorough and the training sessions were extremely helpful. Our team feels confident using the new system.",
         "client": "Summit Partners", "source": "onboarding_survey", "rating": 4},
        {"text": "The reporting dashboard they built is fantastic. Having real-time visibility into our KPIs has transformed how we make decisions. Highly recommend.",
         "client": "DataDriven Co", "source": "review", "rating": 5},
        # Neutral / Mixed
        {"text": "Results have been decent overall. We're seeing some improvement in metrics but slower than expected. The team is responsive but sometimes communication could be better.",
         "client": "Midwest Manufacturing", "source": "monthly_checkin", "rating": 3},
        {"text": "The initial setup took longer than anticipated. However, once everything was configured, the system works well. Would appreciate more frequent updates on progress.",
         "client": "Greenfield LLC", "source": "email", "rating": 3},
        {"text": "We're generally satisfied. The tools work as described. The pricing feels a bit high for what we're getting right now, but we expect more value as we scale.",
         "client": "Pinnacle Services", "source": "survey", "rating": 3},
        {"text": "Good service overall. There were some delays in the first month that were frustrating, but they've since improved their turnaround times.",
         "client": "NovaTech Solutions", "source": "feedback_form", "rating": 4},
        # Negative
        {"text": "We're extremely disappointed with the lack of responsiveness. We've had urgent issues go unresolved for days. The quality of work does not justify the cost.",
         "client": "Coastal Retail Group", "source": "complaint", "rating": 1},
        {"text": "The project is behind schedule and over budget. Communication has been poor and we feel left in the dark about progress. This is not the partnership we expected.",
         "client": "Heritage Financial", "source": "escalation", "rating": 1},
        {"text": "We need to talk about the billing discrepancies. We were quoted one price but the invoices have been consistently higher. This needs to be resolved urgently.",
         "client": "Bayview Properties", "source": "email", "rating": 2},
        {"text": "The deliverables have been inconsistent. Some months are great, others miss the mark entirely. We need more accountability and a clearer process.",
         "client": "Atlas Marketing Group", "source": "quarterly_review", "rating": 2},
        {"text": "Very frustrated with the support response times. When we have a critical issue, we need help within hours not days. Considering other options if this doesn't improve.",
         "client": "Velocity Software", "source": "support_ticket", "rating": 1},
    ]

    return [{
        "date": (datetime.now().strftime("%Y-%m-%d") if i < 5 else
                 f"2026-0{(i%3)+4}-0{(i%9)+1:02d}"),
        "client": samples[i]["client"],
        "source": samples[i]["source"],
        "text": samples[i]["text"],
        "rating": samples[i]["rating"],
    } for i in range(min(count, len(samples)))]


# ── CLI Entry Point ──────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="AI Agency Client Feedback & Sentiment Analyzer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 feedback_analyzer.py feedback.json
  python3 feedback_analyzer.py --text "Great work this quarter, very impressed!"
  python3 feedback_analyzer.py --bulk ./client_feedback/ --report report.json
  python3 feedback_analyzer.py --sample --html dashboard.html
  python3 feedback_analyzer.py --sample --md report.md
        """
    )
    parser.add_argument("file", nargs="?", help="JSON or CSV feedback file")
    parser.add_argument("--text", "-t", help="Analyze a single text input")
    parser.add_argument("--bulk", help="Folder of .txt/.md feedback files")
    parser.add_argument("--sample", "-s", action="store_true",
                        help="Analyze sample data for testing/demo")
    parser.add_argument("--sample-count", type=int, default=15,
                        help="Number of sample entries (default: 15)")
    parser.add_argument("--report", "-r", help="Output JSON report path")
    parser.add_argument("--md", "-m", help="Output Markdown report path")
    parser.add_argument("--html", help="Output HTML dashboard path")
    parser.add_argument("--quiet", "-q", action="store_true",
                        help="Suppress console output")

    args = parser.parse_args()
    analyzer = FeedbackAnalyzer()

    # Load data
    loaded = 0
    if args.file:
        loaded = analyzer.load_file(args.file)
    elif args.text:
        loaded = analyzer.add_text(args.text)
    elif args.bulk:
        loaded = analyzer.load_folder(args.bulk)
    elif args.sample:
        for fb in generate_sample_data(args.sample_count):
            analyzer.feedbacks.append(fb)
            loaded += 1
    else:
        parser.print_help()
        print("\n❗ No input provided. Use --sample for demo data.")
        sys.exit(1)

    if loaded == 0:
        print("❌ No feedback data loaded. Exiting.")
        sys.exit(1)

    # Analyze
    print(f"\n📊 Analyzing {loaded} feedback entries...\n")
    results = analyzer.analyze()
    summary = generate_summary(results)

    # Console output
    if not args.quiet:
        sentiment_emoji = {"positive": "😊", "negative": "😞", "neutral": "😐"}
        print(f"  Overall Sentiment: {sentiment_emoji.get(summary['overall_sentiment'], '❓')} {summary['overall_sentiment'].upper()}")
        print(f"  Avg Score: {summary['avg_sentiment_score']:+.3f}")
        print(f"  😊 Positive: {summary['positive_count']} ({summary['positive_pct']}%)")
        print(f"  😐 Neutral:  {summary['neutral_count']} ({summary['neutral_pct']}%)")
        print(f"  😞 Negative: {summary['negative_count']} ({summary['negative_pct']}%)")
        print(f"\n  🏷️ Top Themes:")
        for t in summary["top_themes"][:5]:
            print(f"    • {t['theme'].replace('_', ' ').title()}: {t['count']} mentions ({t['pct']}%)")
        print(f"\n  ⚡ Urgency: High={summary['urgency_distribution'].get('high',0)}, Medium={summary['urgency_distribution'].get('medium',0)}, Low={summary['urgency_distribution'].get('low',0)}")
        if summary["action_items"]:
            print(f"\n  ✅ Action Items ({len(summary['action_items'])} found):")
            for item in summary["action_items"][:5]:
                print(f"    • {item[:80]}")
        print(f"\n  {loaded} entries analyzed in {len(results)} results.")

    # Save outputs
    outputs = []
    if args.report:
        output = {"summary": summary, "results": results}
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, default=str)
        outputs.append(f"JSON report → {args.report}")

    if args.md:
        md = generate_markdown_report(results, summary)
        with open(args.md, "w", encoding="utf-8") as f:
            f.write(md)
        outputs.append(f"Markdown report → {args.md}")

    if args.html:
        html = generate_html_dashboard(results, summary)
        with open(args.html, "w", encoding="utf-8") as f:
            f.write(html)
        outputs.append(f"HTML dashboard → {args.html}")

    if outputs:
        print(f"\n📁 Generated Reports:")
        for o in outputs:
            print(f"  ✅ {o}")

    return summary, results


if __name__ == "__main__":
    main()
