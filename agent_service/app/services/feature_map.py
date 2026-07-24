"""Curated feature map: SHAP feature name -> human label + actionability.

This is the curated control surface that keeps the LLM from inventing
explanations for factors that are not genuinely user-controllable. The
agent NEVER generates suggestions for features where ``is_actionable`` is
False — it is allowed to *explain* them but must not advise manipulating them.

Features match the 18-column input of the xgboost ACS model
(``xgboost_service/app/services/acs_inference_service.py`` ``ALL_FEATURES``).
The model is the source of truth for feature names; this module provides
the product-layer (human labels, actionability, suggestion hints).

Conventions:
  * ``friendly_name``: short human label, will appear in agent replies.
  * ``is_actionable``: True ONLY if the owner can realistically influence it
    by changing how they receive payments / run their business.
  * ``suggestion_hint``: the steering sentence the LLM may reuse; None when
    not actionable.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureMeta:
    friendly_name: str
    is_actionable: bool
    suggestion_hint: str | None = None


FEATURE_MAP: dict[str, FeatureMeta] = {
    # ── Revenue (actionable) ──────────────────────────────────
    "total_income_proxy": FeatureMeta(
        "total pendapatan",
        True,
        "Meningkatkan volume transaksi cenderung membantu skor ACS Anda.",
    ),
    "avg_monthly_income_proxy": FeatureMeta(
        "rata-rata pendapatan bulanan",
        True,
        "Pendapatan bulanan yang stabil dan meningkat berdampak positif pada skor.",
    ),
    "avg_ticket_size": FeatureMeta(
        "rata-rata nilai transaksi",
        True,
        "Nilai transaksi rata-rata yang lebih besar diasosiasikan dengan skor lebih tinggi — pertimbangkan upselling.",
    ),
    # ── Cash flow consistency (actionable) ────────────────────
    "income_volatility": FeatureMeta(
        "volatilitas pendapatan",
        True,
        "Pendapatan yang stabil dari bulan ke bulan lebih baik daripada fluktuasi besar.",
    ),
    "balance_volatility": FeatureMeta(
        "volatilitas saldo bersih",
        True,
        "Saldo bersih yang stabil menandakan arus kas yang sehat.",
    ),
    # ── Credit usage (actionable for users with loan history) ─
    "avg_utilization": FeatureMeta(
        "rata-rata utilisasi kredit",
        True,
        "Gunakan kredit secara konsisten tanpa melebihi batas.",
    ),
    "max_utilization": FeatureMeta(
        "utilisasi kredit maksimum",
        True,
        "Hindari penggunaan kredit yang mendekati batas maksimum.",
    ),
    # ── Repayment behavior (actionable) ───────────────────────
    "receivable_trend": FeatureMeta(
        "tren piutang",
        True,
        "Pembayaran yang konsisten dan tepat waktu membantu skor Anda.",
    ),
    "dpd_incidence_rate": FeatureMeta(
        "tingkat keterlambatan pembayaran",
        True,
        "Turunkan rasio keterlambatan pembayaran untuk meningkatkan skor.",
    ),
    "max_dpd": FeatureMeta(
        "keterlambatan maksimum",
        True,
        "Hindari keterlambatan pembayaran yang panjang.",
    ),
    # ── Operating consistency (mostly actionable) ─────────────
    "active_months_ratio": FeatureMeta(
        "rasio bulan aktif",
        True,
        "Pertahankan aktivitas transaksi yang konsisten setiap bulan.",
    ),
    "months_since_last_activity": FeatureMeta(
        "bulan sejak aktivitas terakhir",
        True,
        "Transaksi terbaru membantu — usahakan arus masuk yang stabil tanpa jeda panjang.",
    ),
    "tenure_months": FeatureMeta(
        "lama riwayat transaksi",
        False,
        None,
    ),
    # ── Customer base (actionable) ────────────────────────────
    "unique_customer_ratio": FeatureMeta(
        "keragaman pelanggan",
        True,
        "Menerima dari pelanggan yang lebih beragam sedikit positif.",
    ),
    "repeat_customer_rate": FeatureMeta(
        "tingkat pelanggan tetap",
        True,
        "Dorong pelanggan untuk bertransaksi ulang secara teratur.",
    ),
    "merchant_category_consistency": FeatureMeta(
        "konsistensi kategori merchant",
        True,
        "Transaksi di berbagai kategori menunjukkan diversifikasi bisnis yang sehat.",
    ),
    "refund_rate": FeatureMeta(
        "tingkat pengembalian dana",
        True,
        "Kurangi rasio pengembalian dana (refund) untuk membantu skor.",
    ),
    "fraud_flag_rate": FeatureMeta(
        "tingkat transaksi ditandai",
        True,
        "Tinjau dan kurangi transaksi yang ditandai (fraud flag).",
    ),
}


def lookup(feature: str) -> FeatureMeta:
    """Return feature metadata; safely degrades to unknown-but-not-actionable."""
    meta = FEATURE_MAP.get(feature)
    if meta is not None:
        return meta
    return FeatureMeta(
        friendly_name=feature.replace("_", " "),
        is_actionable=False,
        suggestion_hint=None,
    )
