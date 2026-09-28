"""
Tiny helper so the "currently selected engine" is shared across pages via
st.session_state, instead of each page defaulting independently. Keeps the
cross-page "open this engine elsewhere" links genuinely functional.
"""

import streamlit as st

_KEY = "selected_engine_id"


def get_selected_engine(default=None):
    return st.session_state.get(_KEY, default)


def set_selected_engine(engine_id):
    st.session_state[_KEY] = engine_id


def engine_selectbox(label, engine_ids, key=None):
    """A selectbox that defaults to the shared selection when one exists,
    and updates the shared selection whenever the user changes it."""
    engine_ids = list(engine_ids)
    default_engine = get_selected_engine()
    index = engine_ids.index(default_engine) if default_engine in engine_ids else 0

    selected = st.selectbox(label, engine_ids, index=index, key=key)
    set_selected_engine(selected)
    return selected
