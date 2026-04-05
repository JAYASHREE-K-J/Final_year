from pathlib import Path
from datetime import datetime
import time

import streamlit as st
import plotly.express as px

from utils import (
    load_dataset,
    load_model,
    create_feature_vector,
    map_prediction_label,
    map_prediction_color,
    enrich_dataset_with_risk,
    get_crime_type_options,
    get_default_temporal,
    get_location_options,
    get_top_risk_neighborhoods,
    get_location_risk_summary,
    CRIME_SEVERITY_MAP,
    RISK_LABELS,
)
from database import PredictionDatabase
from report_generator import create_pdf_report

RISK_ADVICE = {
    'Low': 'Routine caution is recommended; maintain awareness and travel safely.',
    'Medium': 'Be alert in crowded areas and avoid isolated locations after dark.',
    'High': 'Limit movement, keep communication lines open, and report suspicious activity immediately.',
}

ROOT = Path(__file__).parent
CSS_PATH = ROOT / 'styles.css'

st.set_page_config(
    page_title='Crime AI Intelligence',
    page_icon='🛡️',
    layout='wide',
    initial_sidebar_state='expanded',
)


def load_css():
    if CSS_PATH.exists():
        with open(CSS_PATH, 'r', encoding='utf-8') as file:
            st.markdown(f"<style>{file.read()}</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def get_dataset():
    return load_dataset()


@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()


@st.cache_resource(show_spinner=False)
def get_database():
    return PredictionDatabase()


def render_sidebar():
    st.sidebar.title('Crime AI Intelligence')
    st.sidebar.markdown('A premium crime pattern analysis system with risk forecasting, dashboards and report exports.')
    st.sidebar.markdown('---')
    pages = ['🏠 Home', '🔮 Predict', '📊 Dashboard', '📄 Reports']
    return st.sidebar.radio('Navigation', pages, index=0)


def render_hero(dataset):
    total_crimes = len(dataset)
    unique_areas = dataset['neighborhood'].nunique()
    unique_crime_types = dataset['crime'].nunique()

    st.markdown(
        "<div class='glass-card'>"
        "<h1 class='hero-title'>CRIME AI INTELLIGENCE</h1>"
        "<p class='hero-subtitle'>Turn historical crime data into intelligent risk insights, interactive dashboards, and ready-to-share incident reports.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    cols = st.columns(3, gap='large')
    with cols[0]:
        st.markdown('<div class="metric-box"><h3>Data records</h3><p style="font-size:2rem; font-weight:700;">{:,}</p></div>'.format(total_crimes), unsafe_allow_html=True)
    with cols[1]:
        st.markdown('<div class="metric-box"><h3>Neighborhoods</h3><p style="font-size:2rem; font-weight:700;">{}</p></div>'.format(unique_areas), unsafe_allow_html=True)
    with cols[2]:
        st.markdown('<div class="metric-box"><h3>Crime types</h3><p style="font-size:2rem; font-weight:700;">{}</p></div>'.format(unique_crime_types), unsafe_allow_html=True)

    st.markdown('---')
    feature_cols = st.columns(3, gap='large')
    feature_cards = [
        ('Fast risk forecasts', 'Predict low, medium, or high risk using a trained crime severity model.'),
        ('Interactive exploration', 'Visualize crime distribution, hourly trends, and risk patterns in modern charts.'),
        ('Downloadable reports', 'Generate polished PDF summaries for every prediction with one click.'),
    ]
    for index, (title, text) in enumerate(feature_cards):
        with feature_cols[index]:
            st.markdown(
                f'<div class="report-card"><h4>{title}</h4><p>{text}</p></div>',
                unsafe_allow_html=True,
            )

    top_risk_neighborhoods = get_top_risk_neighborhoods(dataset)
    if top_risk_neighborhoods:
        st.markdown('<div class="glass-card" style="margin-top:1rem;"><h3>Top historical high-risk neighborhoods</h3></div>', unsafe_allow_html=True)
        neighborhood_cols = st.columns(min(len(top_risk_neighborhoods), 5), gap='large')
        for idx, (neighborhood, count) in enumerate(top_risk_neighborhoods.items()):
            if idx >= len(neighborhood_cols):
                break
            neighborhood_cols[idx].markdown(
                f'<div class="metric-box"><h4>{neighborhood}</h4><p style="margin:0; font-size:1.05rem;">{count:,} high-risk records</p></div>',
                unsafe_allow_html=True,
            )


def render_home(dataset, db):
    render_hero(dataset)
    risk_df = enrich_dataset_with_risk(dataset)
    top_crimes = dataset['crime'].value_counts().nlargest(3)
    top_areas = dataset['neighborhood'].value_counts().nlargest(3)
    night_share = dataset['is_night_crime'].mean() * 100 if 'is_night_crime' in dataset.columns else 0

    st.markdown('<div class="glass-card"><h3>Built for modern ML crime workflows</h3><p style="color:#c9d4ff; line-height:1.8;">Experience a fully integrated system that combines intelligent risk prediction, historical pattern analytics, and fast report generation in one premium interface.</p></div>', unsafe_allow_html=True)

    insight_cols = st.columns(3, gap='large')
    insight_cols[0].markdown(f'<div class="report-card"><h4>Top crime types</h4><p>{top_crimes.index.tolist()[0]}</p><p>{top_crimes.iloc[0]:,} incidents</p></div>', unsafe_allow_html=True)
    insight_cols[1].markdown(f'<div class="report-card"><h4>Hotspot neighborhoods</h4><p>{top_areas.index.tolist()[0]}</p><p>{top_areas.iloc[0]:,} incidents</p></div>', unsafe_allow_html=True)
    insight_cols[2].markdown(f'<div class="report-card"><h4>Nighttime crime share</h4><p>{night_share:.1f}% of incidents</p><p>based on historical data</p></div>', unsafe_allow_html=True)

    st.markdown('### Exciting system capabilities')
    st.markdown(
        '''
- **Live prediction history**: every forecast is stored locally and available in dashboards.
- **Confidence-aware output**: the model reports probability confidence when available.
- **Actionable risk advice**: built-in guidance for each predicted risk level.
- **Fast PDF exports**: one-click report generation for stakeholder review.
- **Dataset intelligence**: top crimes, hotspots, and temporal trends all visible at a glance.
        '''
    )

    with st.expander('Interactive dataset explorer'):
        explorer_left, explorer_right = st.columns([3, 1], gap='large')
        with explorer_left:
            filter_crime = st.selectbox('Filter by crime type', ['All'] + sorted(dataset['crime'].dropna().unique()), index=0)
            filter_risk = st.selectbox('Risk level view', ['All', 'Low', 'Medium', 'High'], index=0)
            filter_month = st.selectbox('Month', ['All'] + [str(int(x)) for x in sorted(dataset['crime_month'].dropna().unique())], index=0)
        with explorer_right:
            st.download_button(
                'Download dataset sample',
                data=dataset.sample(n=min(100, len(dataset))).to_csv(index=False).encode('utf-8'),
                file_name='crime_dataset_sample.csv',
                mime='text/csv',
            )
            st.markdown('<p style="color:#c9d4ff; margin-top:0.75rem;">Export a safe dataset snapshot for quick review.</p>', unsafe_allow_html=True)

        explorer_df = risk_df.copy()
        if filter_crime != 'All':
            explorer_df = explorer_df[explorer_df['crime'] == filter_crime]
        if filter_risk != 'All':
            explorer_df = explorer_df[explorer_df['risk_level'] == filter_risk]
        if filter_month != 'All':
            explorer_df = explorer_df[explorer_df['crime_month'] == int(filter_month)]

        st.dataframe(
            explorer_df[['crime', 'neighborhood', 'crime_hour', 'crime_dayofweek', 'risk_level']].head(10),
            use_container_width=True,
        )

    st.markdown('### Recent prediction history')
    recent_predictions = db.fetch_recent(6)
    if recent_predictions:
        st.table(recent_predictions)
    else:
        st.info('No saved predictions yet. Run the Predict tab to generate the first risk forecast.')


def render_prediction(dataset, model, db):
    default_day_name, default_month, default_day, _ = get_default_temporal(dataset)
    crime_types = get_crime_type_options(dataset)
    location_options = get_location_options(dataset)

    st.subheader('Crime risk prediction')
    st.markdown('<p class="section-intro">Use location, crime type and time to estimate incident risk in a modern UI.</p>', unsafe_allow_html=True)

    with st.form('prediction_form'):
        left, right = st.columns(2, gap='large')
        with left:
            location_input = st.selectbox('Location', location_options, index=0)
            time_hour = st.slider('Crime hour', 0, 23, 21, help='Hour of day (0 = midnight, 23 = 11 PM)')
            crime_type = st.selectbox('Crime type', crime_types)

        with right:
            with st.expander('Advanced temporal controls'):
                day_of_week = st.selectbox('Day of week', ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'], index=0 if default_day_name not in ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'] else ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'].index(default_day_name))
                crime_month = st.slider('Month', 1, 12, default_month)
                crime_day = st.slider('Day of month', 1, 31, default_day)
                st.markdown('<p style="color:#b8c7ff; margin-top:0.5rem;">Use advanced settings to tune seasonal and weekday risk context.</p>', unsafe_allow_html=True)

        button_col1, button_col2, button_col3 = st.columns([1, 1.4, 1])
        with button_col2:
            submit_prediction = st.form_submit_button('Predict crime risk')

    st.markdown('<div class="glass-card" style="margin-top:1rem;"><h4>Quick reference</h4><p style="color:#c9d4ff; margin:0;">Use location input as a neighborhood, area code, or address fragment. The system adapts to local crime pattern history.</p></div>', unsafe_allow_html=True)

    if submit_prediction:
        if not location_input.strip():
            st.error('Please provide a location before running the forecast.')
            return

        with st.spinner('Analyzing crime risk...'):
            progress = st.progress(0)
            for progress_value in [0.2, 0.45, 0.75, 1.0]:
                time.sleep(0.08)
                progress.progress(progress_value)
            time.sleep(0.2)
            try:
                features = create_feature_vector(
                    location=location_input,
                    hour=time_hour,
                    day_of_week=day_of_week,
                    month=crime_month,
                    day=crime_day,
                    dataset=dataset,
                )
                predicted_value = int(model.predict(features)[0])
                predicted_label = map_prediction_label(predicted_value)
                predicted_color = map_prediction_color(predicted_label)

                confidence_score = None
                if hasattr(model, 'predict_proba'):
                    try:
                        proba = model.predict_proba(features)[0]
                        confidence_score = max(proba) * 100
                    except Exception:
                        confidence_score = None

                db.insert_prediction(
                    location=location_input,
                    crime_type=crime_type,
                    crime_hour=time_hour,
                    crime_day_of_week=day_of_week,
                    crime_month=crime_month,
                    crime_day=crime_day,
                    predicted_label=predicted_label,
                    predicted_value=predicted_value,
                    notes='Streamlit prediction',
                )

                st.success('Prediction stored successfully in the local history database.')
                confidence_html = ''
                if confidence_score is not None:
                    confidence_html = f"<p style='margin-top:0.45rem; color:#b7d9ff;'>Confidence: <strong>{confidence_score:.1f}%</strong></p>"

                location_risk_profile, location_history_count = get_location_risk_summary(location_input, dataset)
                location_profile_html = (
                    f"<div class='glass-card' style='margin-top:1rem;'>"
                    f"<h4>Location risk profile</h4>"
                    f"<p style='margin:0.2rem 0 0.4rem; color:#c9d4ff;'>Based on historical records for <strong>{location_input}</strong>.</p>"
                    f"<p style='margin:0.2rem 0;'><strong>Low:</strong> {location_risk_profile.get('Low', 0)}% &nbsp;|&nbsp; "
                    f"<strong>Medium:</strong> {location_risk_profile.get('Medium', 0)}% &nbsp;|&nbsp; "
                    f"<strong>High:</strong> {location_risk_profile.get('High', 0)}%</p>"
                    f"<p style='margin:0; color:#a9c7ff;'>Historical records analysed: {location_history_count}</p>"
                    f"</div>"
                )

                st.markdown(location_profile_html, unsafe_allow_html=True)

                explanation_points = []
                if CRIME_SEVERITY_MAP.get(crime_type, 1) == 2:
                    explanation_points.append('The selected crime type is historically high severity.')
                if time_hour >= 22 or time_hour <= 4:
                    explanation_points.append('Late night hours usually correspond to elevated risk.')
                if day_of_week in ['Friday', 'Saturday', 'Sunday']:
                    explanation_points.append('Weekend periods show stronger historical risk patterns.')
                if location_risk_profile.get('High', 0) >= 40:
                    explanation_points.append('This neighborhood has a high historical share of risk incidents.')
                if not explanation_points:
                    explanation_points.append('The predicted risk is based on overall historical patterns in the dataset.')

                st.markdown(
                    '<div class="glass-card" style="background: rgba(15, 22, 50, 0.92); border: 1px solid rgba(111, 133, 255, 0.16); margin-top:1rem;">'
                    '<h4>Prediction reasoning</h4>'
                    '<ul style="margin:0; padding-left:1.2rem; color:#c9d4ff;">'
                    + ''.join(f'<li style="margin:0.35rem 0;">{item}</li>' for item in explanation_points)
                    + '</ul>'
                    '</div>',
                    unsafe_allow_html=True,
                )

                st.markdown('<div class="glass-card" style="margin-top:1rem;"><h4>Feature vector used for prediction</h4></div>', unsafe_allow_html=True)
                st.table(features.T)

                location_rows = dataset[dataset['neighborhood'].astype(str).str.lower() == location_input.lower()]
                if location_rows.empty:
                    location_rows = dataset[dataset['neighborhood'].astype(str).str.contains(location_input, case=False, na=False)]
                if location_rows.empty:
                    location_rows = dataset

                loc_risk_counts = location_rows['crime'].map(CRIME_SEVERITY_MAP).fillna(1).astype(int).map(RISK_LABELS).value_counts().reindex(['Low', 'Medium', 'High'], fill_value=0)
                index_name = loc_risk_counts.index.name or 'index'
                loc_risk_df = loc_risk_counts.reset_index(name='count').rename(columns={index_name: 'Risk'})
                loc_fig = px.bar(
                    loc_risk_df,
                    x='Risk', y='count', color='Risk',
                    color_discrete_map={'Low': '#22c55e', 'Medium': '#f59e0b', 'High': '#ef4444'},
                    title='Historical risk distribution for the selected location',
                )
                loc_fig.update_layout(showlegend=False, margin=dict(t=40, b=20, l=0, r=0))
                st.plotly_chart(loc_fig, use_container_width=True)

                st.markdown(
                    f"<div class='glass-card prediction-card' style='border-left: 5px solid {predicted_color};'>"
                    f"<h2 style='margin-bottom:0.4rem; color:{predicted_color};'>Risk level: {predicted_label}</h2>"
                    f"<p style='color:#c8d4ff; margin:0;'>Predicted risk score: <strong>{predicted_value}</strong></p>"
                    f"<p style='margin-top:0.8rem;'>Selected crime type: <strong>{crime_type}</strong></p>"
                    f"<p style='margin-top:0.5rem; color:#a9c7ff;'>Estimated on {day_of_week}, {crime_month}/{crime_day}</p>"
                    f"{confidence_html}"
                    f"</div>",
                    unsafe_allow_html=True,
                )

                advice = RISK_ADVICE.get(predicted_label, '')
                st.markdown(
                    f"<div class='glass-card' style='background: rgba(20, 32, 74, 0.87); border: 1px solid rgba(113, 106, 255, 0.22);'>"
                    f"<h4 style='margin-bottom:0.35rem; color:#a9c7ff;'>Actionable insight</h4>"
                    f"<p style='margin:0; line-height:1.7; color:#d7e0ff;'>{advice}</p>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.balloons()

                st.session_state.last_prediction = {
                    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'location': location_input,
                    'crime_type': crime_type,
                    'crime_hour': time_hour,
                    'crime_day_of_week': day_of_week,
                    'crime_month': crime_month,
                    'crime_day': crime_day,
                    'predicted_label': predicted_label,
                    'predicted_value': predicted_value,
                }

            except Exception as exc:
                st.error(f'Unable to generate prediction: {exc}')

    if st.session_state.last_prediction:
        pred = st.session_state.last_prediction
        st.markdown(
            f"<div class='glass-card' style='margin-top:1.5rem;'>"
            f"<h4 style='margin-bottom:0.35rem; color:#d6e1ff;'>Latest prediction snapshot</h4>"
            f"<p><strong>Location:</strong> {pred['location']}</p>"
            f"<p><strong>Crime type:</strong> {pred['crime_type']}</p>"
            f"<p><strong>Risk level:</strong> {pred['predicted_label']}</p>"
            f"<p><strong>Time:</strong> {pred['crime_day_of_week']}, {pred['crime_month']}/{pred['crime_day']} at {pred['crime_hour']}:00</p>"
            f"</div>",
            unsafe_allow_html=True,
        )


def render_dashboard(dataset, db):
    st.subheader('Interactive crime analytics')
    risk_df = enrich_dataset_with_risk(dataset)

    filter_col1, filter_col2 = st.columns([3, 1], gap='large')
    with filter_col1:
        dashboard_risk = st.selectbox('Filter by risk level', ['All', 'Low', 'Medium', 'High'], index=0)
        dashboard_crime = st.selectbox('Filter by crime type', ['All'] + sorted(dataset['crime'].dropna().unique()), index=0)
    with filter_col2:
        st.download_button(
            'Export dashboard sample',
            data=risk_df.sample(n=min(100, len(risk_df))).to_csv(index=False).encode('utf-8'),
            file_name='crime_dashboard_sample.csv',
            mime='text/csv',
        )

    dashboard_df = risk_df.copy()
    if dashboard_risk != 'All':
        dashboard_df = dashboard_df[dashboard_df['risk_level'] == dashboard_risk]
    if dashboard_crime != 'All':
        dashboard_df = dashboard_df[dashboard_df['crime'] == dashboard_crime]

    total_incidents = len(dashboard_df)
    top_crime = dashboard_df['crime'].value_counts().nlargest(1).index[0] if not dashboard_df.empty else 'N/A'
    hotspot = dashboard_df['reporting_area'].value_counts().nlargest(1).index[0] if not dashboard_df.empty else 'N/A'
    trend_hour = dashboard_df.groupby('crime_hour').size().reset_index(name='count') if not dashboard_df.empty else dataset.groupby('crime_hour').size().reset_index(name='count')
    trend_month = dashboard_df.groupby('crime_month').size().reset_index(name='count') if not dashboard_df.empty else dataset.groupby('crime_month').size().reset_index(name='count')
    high_risk_areas = dashboard_df[dashboard_df['risk_level'] == 'High']['neighborhood'].value_counts().nlargest(3)
    top_risk_area = ', '.join(high_risk_areas.index.tolist()) if not high_risk_areas.empty else 'N/A'
    weekend_share = (dataset['crime_dayofweek'].isin(['Saturday', 'Sunday']).mean()) * 100

    metrics = st.columns(4, gap='large')
    metrics[0].metric('Total incidents', f'{total_incidents:,}')
    metrics[1].metric('Top crime', top_crime)
    metrics[2].metric('High risk areas', top_risk_area)
    metrics[3].metric('Weekend share', f'{weekend_share:.1f}%')

    bar_data = dataset['crime'].value_counts().nlargest(10).reset_index()
    bar_data.columns = ['Crime type', 'Count']
    fig1 = px.bar(bar_data, x='Count', y='Crime type', orientation='h', title='Top 10 crime types', color='Count', color_continuous_scale='Aggrnyl')

    risk_counts = risk_df['risk_level'].value_counts().reset_index()
    risk_counts.columns = ['Risk', 'Count']
    fig2 = px.pie(risk_counts, names='Risk', values='Count', title='Risk level distribution', color='Risk', color_discrete_map={'Low': '#27ae60', 'Medium': '#f1c40f', 'High': '#e74c3c'})

    fig3 = px.line(trend_hour, x='crime_hour', y='count', title='Crime incidents by hour', markers=True)
    fig3.update_layout(xaxis_title='Hour of day', yaxis_title='Incident count')

    fig4 = px.bar(trend_month, x='crime_month', y='count', title='Crime volume by month', color='count', color_continuous_scale='Blues')
    fig4.update_layout(xaxis_title='Month', yaxis_title='Incident count')

    row1, row2 = st.columns(2, gap='large')
    with row1:
        st.plotly_chart(fig1, use_container_width=True)
    with row2:
        st.plotly_chart(fig2, use_container_width=True)

    row3, row4 = st.columns(2, gap='large')
    with row3:
        st.plotly_chart(fig3, use_container_width=True)
    with row4:
        st.plotly_chart(fig4, use_container_width=True)

    with st.expander('High-risk neighborhoods to monitor'):
        if not high_risk_areas.empty:
            st.table(high_risk_areas.reset_index().rename(columns={'index': 'Neighborhood', 'neighborhood': 'High risk incidents'}))
        else:
            st.write('No high-risk neighborhood summary available.')

    st.markdown('### Recent model predictions')
    history = db.fetch_recent(6)
    if history:
        st.table(history)
    else:
        st.info('No prediction history is available yet. Run a prediction to populate the dashboard.')


def render_reports(db):
    st.subheader('Report generation')
    st.write('Download a polished PDF snapshot for the latest crime prediction.')

    recent = db.fetch_recent(1)
    if not recent:
        st.warning('No prediction record found yet. Please run a prediction first.')
        return

    report_data = recent[0]
    pdf_bytes = create_pdf_report(report_data)

    st.markdown(
        '<div class="glass-card"><h4>Latest prediction summary</h4>'
        f'<p><strong>Location:</strong> {report_data["location"]}</p>'
        f'<p><strong>Crime type:</strong> {report_data["crime_type"]}</p>'
        f'<p><strong>Risk level:</strong> {report_data["predicted_label"]}</p></div>',
        unsafe_allow_html=True,
    )

    st.download_button(
        'Download PDF report',
        data=pdf_bytes,
        file_name='crime_prediction_report.pdf',
        mime='application/pdf',
    )


def render_about():
    st.subheader('About Crime AI Intelligence')
    st.markdown(
        '''
- Fully built with Streamlit, SQLite, Plotly and ReportLab.
- Uses the existing dataset and pretrained model without retraining.
- Designed for final-year projects, demos, and startup-grade prototypes.
        '''
    )
    st.markdown('---')
    st.markdown('**How it works**')
    st.markdown(
        'The app loads the dataset and model from the project folder, transforms user inputs into model features, stores results in SQLite, and generates interactive charts and PDF reports.'
    )


def main():
    load_css()
    if 'last_prediction' not in st.session_state:
        st.session_state.last_prediction = None

    try:
        dataset = get_dataset()
        model = get_model()
        db = get_database()
    except Exception as error:
        st.error(f'Unable to start the application: {error}')
        return

    page = render_sidebar()

    if page == '🏠 Home':
        render_home(dataset, db)
    elif page == '🔮 Predict':
        render_prediction(dataset, model, db)
    elif page == '📊 Dashboard':
        render_dashboard(dataset, db)
    elif page == '📄 Reports':
        render_reports(db)


if __name__ == '__main__':
    main()