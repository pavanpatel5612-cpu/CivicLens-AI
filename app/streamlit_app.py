"""Streamlit app entry point.

This is the main CivicLens AI dashboard.
It uses existing backend modules (DB, NLP, severity, priority, duplicate, vision).
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import streamlit as st

# Ensure project root and src/ are importable when running: streamlit run app/streamlit_app.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from app.components.ui import apply_theme, metric_card, page_header  # noqa: E402
from app.services import (  # noqa: E402
    analyze_complaint,
    ensure_database,
    get_analytics_summary,
    get_complaint_details,
    get_complaint_table,
    get_overview_data,
    load_models,
    run_image_analysis,
    run_video_analysis,
    save_complaint_from_analysis,
    update_complaint_status,
)
from civiclens.config import (  # noqa: E402
    DB_PATH,
    VISION_OUTPUT_DIR,
    YOLO_CONFIDENCE_THRESHOLD,
    YOLO_MODEL_PATH,
)

UPLOADS_DIR = PROJECT_ROOT / "outputs" / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

from civiclens.nlp.labels import CATEGORIES  # noqa: E402
from civiclens.utils.validators import is_non_empty_text  # noqa: E402


st.set_page_config(page_title="CivicLens AI", page_icon="🏙️", layout="wide")
apply_theme()
ensure_database()


@st.cache_resource
def cached_models():
    """Load ML models once per Streamlit session."""
    return load_models()


def _save_uploaded_image(uploaded_file) -> str:
    """Save uploaded image to outputs/uploads and return the path."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(uploaded_file.name).name.replace(" ", "_")
    save_path = UPLOADS_DIR / safe_name

    # Avoid overwriting by adding a numeric suffix.
    if save_path.exists():
        stem = save_path.stem
        suffix = save_path.suffix
        i = 1
        while save_path.exists():
            save_path = UPLOADS_DIR / f"{stem}_{i}{suffix}"
            i += 1

    save_path.write_bytes(uploaded_file.getbuffer())
    return str(save_path)


def render_sidebar() -> str:
    st.sidebar.markdown("## 🏙️ CivicLens AI")
    st.sidebar.caption("Smart City Problem Intelligence System")
    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview Dashboard",
            "Submit Complaint",
            "AI Image Analysis",
            "Complaint Management",
            "Analytics",
        ],
    )
    st.sidebar.markdown("---")
    st.sidebar.caption(f"Database: {DB_PATH}")
    st.sidebar.caption(f"YOLO model path: {YOLO_MODEL_PATH}")
    return page


def page_overview() -> None:
    page_header("Overview Dashboard", "Live summary from the SQLite complaint database (no hardcoded stats).")
    overview = get_overview_data(limit_recent=10)
    stats = overview["stats"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Total Complaints", stats["total"], "All complaints in database")
    with c2:
        metric_card("Pending Complaints", stats["pending"], "Open + In Progress")
    with c3:
        metric_card("Resolved Complaints", stats["resolved"], "Resolved + Closed")
    with c4:
        metric_card("High Priority", stats["high_priority"], "Priority score >= 70")

    st.markdown("### Complaint Category Analytics")
    category_counts = overview.get("category_counts", {})
    if not category_counts:
        st.info("No complaints found yet. Submit a complaint to see analytics.")
        return

    import pandas as pd
    import plotly.express as px

    df = pd.DataFrame({"Category": list(category_counts.keys()), "Count": list(category_counts.values())})
    fig = px.bar(df, x="Category", y="Count", color="Category", title="Complaints by Category")
    fig.update_layout(paper_bgcolor="#0b223d", plot_bgcolor="#0b223d", font_color="#e6f2ff")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Recent Complaints")
    recent = overview.get("recent", [])
    if recent:
        st.dataframe(pd.DataFrame(recent), use_container_width=True, hide_index=True)
    else:
        st.info("No complaints to display yet.")


def page_submit_complaint() -> None:
    import pandas as pd
    page_header("Submit Complaint", "Analyze and save a complaint using existing ML, priority, and duplicate-detection modules.")

    models = cached_models()
    if models["errors"]:
        st.warning("Some models are not available. You can still submit manually, but predictions may fail until models are trained/available.")
        for err in models["errors"]:
            st.caption(f"- {err}")

    with st.form("submit_complaint_form"):
        complaint_text = st.text_area("Complaint text", placeholder="Describe the civic issue clearly...")
        image_file = st.file_uploader("Upload image (optional)", type=["jpg", "jpeg", "png", "bmp", "webp"])

        col1, col2, col3 = st.columns(3)
        with col1:
            category_choice = st.selectbox("Category (optional override)", ["Auto (ML model)"] + CATEGORIES)
        with col2:
            complaint_frequency = st.number_input("Complaint frequency (similar reports)", min_value=0, max_value=30, value=1, step=1)
        with col3:
            public_risk = st.slider("Public risk (1-10)", min_value=1, max_value=10, value=5)

        duration_days = st.slider("Duration (days)", min_value=0, max_value=60, value=1)

        analyze_btn = st.form_submit_button("Analyze Complaint")
        save_btn = st.form_submit_button("Analyze & Save Complaint")

    if not (analyze_btn or save_btn):
        st.info("Fill the form and click **Analyze Complaint** or **Analyze & Save Complaint**.")
        return

    if not is_non_empty_text(complaint_text):
        st.error("Complaint text is required.")
        return

    # Save uploaded image (optional) so the image path can be stored in DB
    saved_image_path = _save_uploaded_image(image_file) if image_file else None

    category_override = None if category_choice == "Auto (ML model)" else category_choice

    try:
        analysis = analyze_complaint(
            complaint_text=complaint_text,
            category_override=category_override,
            complaint_frequency=int(complaint_frequency),
            public_risk=int(public_risk),
            duration_days=int(duration_days),
            nlp_model=models["nlp_model"],
            severity_model=models["severity_model"],
        )
    except Exception as e:
        st.error(f"Could not analyze complaint: {e}")
        st.caption("Tip: Train models first if needed (see README: scripts/train_nlp.py and scripts/train_severity.py).")
        return

    # Show analysis results (actual module outputs)
    st.markdown("### Analysis Result")
    a1, a2, a3, a4 = st.columns(4)
    with a1:
        metric_card("Category", analysis["category"], f"Source: {analysis['category_source']}")
    with a2:
        metric_card("Severity", analysis["severity"], f"Confidence: {analysis['severity_confidence']:.2f}")
    with a3:
        metric_card("Priority Score", analysis["priority_score"], f"Level: {analysis['priority_level']}")
    with a4:
        dup = analysis["duplicate"]
        metric_card("Duplicate Matches", dup["match_count"], "Similar existing complaints")

    if analysis.get("category_confidence") is not None:
        st.caption(f"Category model confidence: {analysis['category_confidence']:.4f}")

    # Duplicate warning
    dup = analysis["duplicate"]
    if dup["is_duplicate"]:
        st.warning("Possible duplicate complaint detected. Review matches before creating a new record.")
        st.dataframe(pd.DataFrame(dup["matches"]), use_container_width=True, hide_index=True)
    else:
        st.success("No duplicate complaints found above the configured similarity threshold.")

    with st.expander("Priority formula breakdown (transparent)"):
        st.json(analysis["priority_breakdown"])

    # Save to DB if requested
    if save_btn:
        try:
            complaint_id = save_complaint_from_analysis(analysis, image_path=saved_image_path)
            st.success(f"Complaint saved to SQLite (ID: {complaint_id}).")
            if saved_image_path:
                st.caption(f"Saved image path: {saved_image_path}")
        except Exception as e:
            st.error(f"Failed to save complaint: {e}")
    elif saved_image_path:
        st.caption(f"Uploaded image saved locally: {saved_image_path} (not linked to a DB record because you chose Analyze only).")


def page_ai_image_analysis() -> None:
    import pandas as pd
    page_header("AI Image Analysis", "Run the existing YOLO pipeline on an uploaded image or video (actual detections only).")

    st.info(
        "Note: Standard COCO-pretrained YOLO models do **not** natively detect pothole or garbage. "
        "This page shows what the loaded model actually detects and clearly lists unsupported civic classes."
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        conf = st.slider("Confidence threshold", min_value=0.05, max_value=0.95, value=float(YOLO_CONFIDENCE_THRESHOLD), step=0.05)
    with col2:
        st.text_input("Configured YOLO model path", value=str(YOLO_MODEL_PATH), disabled=True)

    tab_image, tab_video = st.tabs(["Image Detection", "Video Detection (Sampled Frames)"])

    with tab_image:
        image_file = st.file_uploader("Upload a civic issue image", type=["jpg", "jpeg", "png", "bmp", "webp"], key="vision_upload")
        if not image_file:
            st.caption("Upload an image to run detection.")
        else:
            saved_image_path = _save_uploaded_image(image_file)
            st.image(saved_image_path, caption="Uploaded image", use_container_width=True)

            if st.button("Run YOLO Image Detection", key="run_image_detect"):
                try:
                    result = run_image_analysis(saved_image_path, conf_threshold=float(conf), model_path=YOLO_MODEL_PATH)
                except FileNotFoundError as e:
                    st.error(str(e))
                    st.caption("Place a YOLO .pt model at the configured path (or update YOLO_MODEL_PATH in config.py).")
                except Exception as e:
                    st.error(f"Detection failed: {e}")
                else:
                    st.markdown("### Detection Results (Actual)")
                    m1, m2, m3 = st.columns(3)
                    with m1:
                        metric_card("Detections", result["num_detections"], "Objects above confidence threshold")
                    with m2:
                        metric_card("Model Classes", result["model_classes_count"], "Classes available in loaded model")
                    with m3:
                        metric_card("Threshold", result["conf_threshold"], "Confidence cutoff")

                    if result.get("annotated_image_path"):
                        st.image(result["annotated_image_path"], caption="Annotated output image (saved)", use_container_width=True)
                        st.caption(f"Annotated image saved to: {result['annotated_image_path']}")
                    else:
                        st.warning("No annotated image was saved.")

                    if result["detections"]:
                        det_rows = [{"label": d["label"], "confidence": d["confidence"], "bbox_xyxy": str(d["bbox_xyxy"])} for d in result["detections"]]
                        st.dataframe(pd.DataFrame(det_rows), use_container_width=True, hide_index=True)
                    else:
                        st.warning("No objects detected above the selected confidence threshold.")

                    st.markdown("#### Model Class Support (Transparency)")
                    s1, s2 = st.columns(2)
                    with s1:
                        st.write("**Supported civic classes (in this model):**")
                        st.write(result.get("supported_civic_classes") or ["(none)"])
                    with s2:
                        st.write("**Unsupported civic classes (in this model):**")
                        st.write(result.get("unsupported_civic_classes") or ["(none)"])
                    st.caption(result.get("note", ""))

    with tab_video:
        st.caption("Video detection is frame-sampled for a lightweight demo (not full tracking).")
        vcol1, vcol2 = st.columns(2)
        with vcol1:
            frame_stride = st.number_input("Frame stride (process every Nth frame)", min_value=1, max_value=30, value=5, step=1)
        with vcol2:
            max_frames = st.number_input("Max sampled frames", min_value=1, max_value=60, value=15, step=1)

        video_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"], key="video_upload")
        if not video_file:
            st.caption("Upload a short video to run sampled-frame detection.")
        else:
            UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            suffix = Path(video_file.name).suffix.lower() or ".mp4"
            save_path = UPLOADS_DIR / f"video_{uuid.uuid4().hex}{suffix}"
            save_path.write_bytes(video_file.getbuffer())
            st.caption(f"Saved uploaded video to: {save_path}")
            st.video(str(save_path))

            if st.button("Run YOLO Video Detection (Sampled)", key="run_video_detect"):
                try:
                    with st.spinner("Running sampled-frame video detection (may take time on free cloud CPU)..."):
                        result = run_video_analysis(
                            video_path=save_path,
                            conf_threshold=float(conf),
                            model_path=YOLO_MODEL_PATH,
                            frame_stride=int(frame_stride),
                            max_frames=int(max_frames),
                        )
                except FileNotFoundError as e:
                    st.error(str(e))
                    st.caption("Place a YOLO .pt model at the configured path (or update YOLO_MODEL_PATH in config.py).")
                except Exception as e:
                    st.error(f"Video detection failed: {e}")
                else:
                    m1, m2, m3, m4 = st.columns(4)
                    with m1:
                        metric_card("Sampled Frames", result.get("sampled_frames", 0), "Frames analyzed")
                    with m2:
                        metric_card("Total Detections", result.get("total_detections", 0), "Across sampled frames")
                    with m3:
                        metric_card("Model Classes", result.get("model_classes_count", 0), "Available in model")
                    with m4:
                        metric_card("Threshold", result.get("conf_threshold", conf), "Confidence cutoff")

                    class_counts = result.get("class_counts", {})
                    if class_counts:
                        st.markdown("#### Detected Class Counts (sampled frames)")
                        cc_df = pd.DataFrame([{"label": k, "count": v} for k, v in class_counts.items()]).sort_values("count", ascending=False)
                        st.dataframe(cc_df, use_container_width=True, hide_index=True)
                    else:
                        st.warning("No objects detected in sampled frames at the selected threshold.")

                    frames = result.get("frames", [])
                    if frames:
                        st.markdown("#### Annotated Sample Frames")
                        # Show up to 6 frames
                        for fr in frames[:6]:
                            st.image(fr["annotated_image_path"], caption=f"Frame {fr['frame_index']} (detections: {fr['num_detections']})", use_container_width=True)
                        if len(frames) > 6:
                            st.caption(f"Showing 6 of {len(frames)} annotated frames. All saved under outputs/detections.")
                    st.caption(result.get("note", ""))


def page_complaint_management() -> None:
    import pandas as pd
    page_header("Complaint Management", "View, search, filter, and update complaints stored in SQLite.")

    # Filters
    f1, f2, f3 = st.columns([1, 1, 2])
    with f1:
        status_filter = st.selectbox("Status", ["All", "open", "in_progress", "resolved", "closed"])
    with f2:
        category_filter = st.selectbox("Category", ["All"] + CATEGORIES + ["Uncategorized"])
    with f3:
        search_text = st.text_input("Search (ID or text)")

    complaints = get_complaint_table(status=status_filter, category=category_filter, search_text=search_text)
    st.caption(f"Showing {len(complaints)} complaint(s) from the database.")

    if not complaints:
        st.info("No complaints match the current filters.")
        return

    df = pd.DataFrame(complaints)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("### Update Complaint Status")
    complaint_ids = [int(c["id"]) for c in complaints if c.get("id") is not None]
    selected_id = st.selectbox("Select complaint ID", complaint_ids)
    new_status = st.selectbox("New status", ["open", "in_progress", "resolved", "closed"], key="new_status_select")

    if st.button("Update Status"):
        try:
            ok = update_complaint_status(int(selected_id), new_status)
            if ok:
                st.success(f"Complaint {selected_id} updated to '{new_status}'. Refreshing...")
                st.rerun()
            else:
                st.error("Complaint not found (no update performed).")
        except Exception as e:
            st.error(f"Failed to update complaint: {e}")

    st.markdown("### Complaint Details")
    details = get_complaint_details(int(selected_id))
    if details:
        st.json(details)
        if details.get("image_path") and Path(details["image_path"]).exists():
            st.image(details["image_path"], caption="Complaint image", use_container_width=True)
    else:
        st.warning("Selected complaint was not found.")


def page_analytics() -> None:
    import plotly.express as px
    import pandas as pd
    page_header("Analytics", "Charts based on actual complaint records in SQLite.")

    summary = get_analytics_summary()
    category_counts = summary.get("category", {})
    severity_counts = summary.get("severity", {})
    priority_counts = summary.get("priority", {})

    if not category_counts and sum(severity_counts.values()) == 0:
        st.info("No data available yet. Submit complaints to populate analytics.")
        return

    col1, col2 = st.columns(2)

    with col1:
        cat_df = pd.DataFrame({"Category": list(category_counts.keys()), "Count": list(category_counts.values())})
        if not cat_df.empty:
            fig1 = px.pie(cat_df, names="Category", values="Count", title="Category Distribution")
            fig1.update_layout(paper_bgcolor="#0b223d", font_color="#e6f2ff")
            st.plotly_chart(fig1, use_container_width=True)
        else:
            st.info("No category data yet.")

    with col2:
        sev_df = pd.DataFrame({"Severity": list(severity_counts.keys()), "Count": list(severity_counts.values())})
        fig2 = px.bar(sev_df, x="Severity", y="Count", title="Severity Distribution")
        fig2.update_layout(paper_bgcolor="#0b223d", plot_bgcolor="#0b223d", font_color="#e6f2ff")
        st.plotly_chart(fig2, use_container_width=True)

    pr_df = pd.DataFrame({"Priority Level": list(priority_counts.keys()), "Count": list(priority_counts.values())})
    fig3 = px.bar(pr_df, x="Priority Level", y="Count", title="Priority Distribution (from stored priority scores)")
    fig3.update_layout(paper_bgcolor="#0b223d", plot_bgcolor="#0b223d", font_color="#e6f2ff")
    st.plotly_chart(fig3, use_container_width=True)

    st.caption("All charts are computed from real SQLite data in the local database.")


def main() -> None:
    page = render_sidebar()

    if page == "Overview Dashboard":
        page_overview()
    elif page == "Submit Complaint":
        page_submit_complaint()
    elif page == "AI Image Analysis":
        page_ai_image_analysis()
    elif page == "Complaint Management":
        page_complaint_management()
    elif page == "Analytics":
        page_analytics()


if __name__ == "__main__":
    main()
