from playwright.sync_api import expect, Page
import re
import socket
import time
from sklearn.datasets import make_blobs
import persistable
import pytest
import numpy as np


pytest.importorskip("dash")


def start_test_ui(interactive, **kwargs):
    port = interactive.start_ui(debug=True, **kwargs)
    address = ("127.0.0.1", port)
    deadline = time.monotonic() + 15
    while True:
        try:
            with socket.create_connection(address, timeout=0.25):
                return f"http://{address[0]}:{port}/"
        except OSError as error:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Dash did not listen on {address[0]}:{port}") from error
            time.sleep(0.05)


@pytest.fixture(autouse=True)
def setup():
    global pi
    global url
    global default_params

    X = make_blobs(100, centers=2, random_state=1)[0]
    # TODO: figure out why in github CI we can't use use the loky backend for joblib
    p = persistable.Persistable(X, debug=True, threading=True)
    pi = persistable.PersistableInteractive(p)
    url = start_test_ui(pi)

    default_params = {
        "n_clusters": 1,
        "start": [1.356663723496982, 0.250030517578125],
        "end": [4.069991170490947, 0.083343505859375],
    }

    yield


# buttons
def ccf_compute_button_locator(page):
    return page.locator("button#compute-ccf-button-")


def ccf_vineyard_input_selection_radio_on_locator(page):
    return page.locator(
        "div#ccf-plot-controls-div-.parameters div#interactive-inputs-selection- :text('Family of lines')"
    )


def ccf_details_locator(page):
    return page.locator("details#ccf-details-")


def pv_compute_button_locator(page):
    return page.locator("button#compute-pv-button-")


def pv_parameter_selection_radio_on_locator(page):
    return page.locator(
        "div#pv-plot-controls-div-.parameters div#display-parameter-selection-pv- :text('On')"
    )


def pv_export_parameters_button_locator(page):
    return page.locator("button#export-parameters-button-pv-")


def pv_details_locator(page):
    return page.locator("details#pv-details-")


# input fields
def ccf_granularity_input_locator(page):
    return page.locator("#granularity-")

def ccf_cores_input_locator(page):
    return page.locator("#num-jobs-ccf-")

def pv_granularity_input_locator(page):
    return page.locator("#granularity-pv-")

def pv_cores_input_locator(page):
    return page.locator("#num-jobs-pv-")


# other objects
def ccf_controls_div_locator(page):
    return page.locator("div#ccf-plot-controls-div-")


def ccf_density_threshold_label_locator(page):
    return page.locator("div#ccf-plot- text[data-unformatted='Density threshold']")


def ccf_1st_line_start_label_locator(page):
    return page.locator("div#ccf-plot- text[data-unformatted='1st line start']")


def pv_prominence_label_locator(page):
    return page.locator("div#pv-plot- text[data-unformatted='Prominence']")


def pv_parameter_selection_locator(page):
    return page.locator("div#pv-plot-controls-div- div#parameter-selection-div-pv-")


def test_app_title(page: Page):
    global pi
    global url

    # TODO: set timeout globally
    timeout_milliseconds = 180000
    
    page.goto(url, timeout=timeout_milliseconds)

    expect(page).to_have_title(re.compile("Persistable"), timeout=timeout_milliseconds)

def test_save_ui(page: Page):

    # TODO: set timeout globally
    timeout_milliseconds = 180000

    page.goto(url, timeout=timeout_milliseconds)

    # ccf
    ccf_details_locator(page).click()
    ccf_granularity_input_locator(page).fill("4")

    expect(ccf_density_threshold_label_locator(page)).not_to_be_visible(timeout=timeout_milliseconds)
    expect(ccf_controls_div_locator(page)).not_to_be_visible(timeout=timeout_milliseconds)
    ccf_compute_button_locator(page).click()
    expect(ccf_density_threshold_label_locator(page)).to_be_visible(timeout=timeout_milliseconds)
    expect(ccf_controls_div_locator(page)).to_be_visible(timeout=timeout_milliseconds)

    expect(ccf_1st_line_start_label_locator(page)).not_to_be_visible(timeout=timeout_milliseconds)
    ccf_vineyard_input_selection_radio_on_locator(page).click(timeout=timeout_milliseconds)
    expect(ccf_1st_line_start_label_locator(page)).to_be_visible(timeout=timeout_milliseconds)

    # pv
    pv_details_locator(page).click()
    pv_granularity_input_locator(page).fill("2")

    expect(pv_prominence_label_locator(page)).not_to_be_visible(timeout=timeout_milliseconds)
    pv_compute_button_locator(page).click()
    expect(pv_prominence_label_locator(page)).to_be_visible(timeout=timeout_milliseconds)

    expect(pv_parameter_selection_locator(page)).not_to_be_visible(timeout=timeout_milliseconds)
    pv_parameter_selection_radio_on_locator(page).click()
    expect(pv_parameter_selection_locator(page)).to_be_visible(timeout=timeout_milliseconds)

    export_from(page, pv_export_parameters_button_locator(page))

    # save and retreive ui state
    ui_state = pi.save_ui_state()

    X = make_blobs(100, centers=2, random_state=1)[0]
    p2 = persistable.Persistable(X, debug=True, threading=True)
    pi2 = persistable.PersistableInteractive(p2)
    url2 = start_test_ui(pi2, ui_state=ui_state)
    page.goto(url2, timeout=timeout_milliseconds)

    ccf_details_locator(page).click()
    ccf_compute_button_locator(page).click()
    expect(ccf_1st_line_start_label_locator(page)).to_be_visible(timeout=15000)
    expect(page.locator("#x-start-first-line-")).to_have_value(
        str(ui_state["x-start-first-line-"])
    )

    pv_details_locator(page).click()
    pv_compute_button_locator(page).click()
    pv_parameter_selection_radio_on_locator(page).click()
    export_from(page, pv_export_parameters_button_locator(page))

    params = pi2._chosen_parameters()

    assert params["n_clusters"] == default_params["n_clusters"]
    np.testing.assert_almost_equal(
        np.array(params["start"]), np.array(default_params["start"])
    )
    np.testing.assert_almost_equal(
        np.array(params["end"]), np.array(default_params["end"])
    )


def open_ccf(page, app_url=None):
    page.goto(app_url or url)
    ccf_details_locator(page).click()
    ccf_granularity_input_locator(page).fill("4")
    ccf_compute_button_locator(page).click()
    expect(ccf_controls_div_locator(page)).to_be_visible(timeout=15000)


def export_from(page, button):
    with page.expect_response(
        lambda response: response.request.method == "POST"
        and (response.request.post_data_json or {}).get("output") == "exported-parameter-.data"
    ) as response:
        button.click()
    assert response.value.ok
    return response.value


def test_zero_weight_plot_defaults_use_one_density_tick(page):
    points = np.arange(4, dtype=float).reshape(-1, 1)
    model = persistable.Persistable(points, measure=[1, 0, 0, 0], n_neighbors=1, threading=True)
    app_url = start_test_ui(persistable.PersistableInteractive(model))
    open_ccf(page, app_url)
    expect(page.locator("#ccf-plot- .ytick text")).to_have_text(["0"])

    extras = page.locator("#ccf-extras-")
    extras.evaluate("element => element.parentElement.hidden = false")
    extras.locator("summary").click()
    page.locator("#granularity-ri-").fill("4")
    page.locator("#compute-ri-button-").click()
    display = page.locator("#display-ri- :text-is('Yes')")
    expect(display).to_be_visible(timeout=15000)
    display.click()
    expect(page.locator("#ccf-plot- .scatterlayer .trace").first).to_be_visible(timeout=15000)
    expect(page.locator("#ccf-plot- .ytick text")).to_have_text(["0"])


@pytest.mark.parametrize("edit", ["6", ""])
def test_single_line_exports_the_plotted_endpoints(page, edit):
    open_ccf(page)
    page.locator("#interactive-inputs-selection- :text-is('Line')").click()
    page.locator("#pd-details- summary").click()
    endpoint = page.locator("#x-end-line-")
    plotted_endpoint = float(endpoint.input_value())
    page.locator("#compute-pd-button-").click()
    expect(page.locator("#pd-plot-controls-div-")).to_be_visible(timeout=15000)
    page.locator("#display-parameter-selection-pd- :text-is('On')").click()
    endpoint.fill(edit)
    endpoint.press("Tab")
    export_from(page, page.locator("#export-parameters-button-pd-"))
    assert pi._chosen_parameters()["end"][0] == plotted_endpoint


@pytest.mark.parametrize("panel", ["pd", "pv"])
@pytest.mark.parametrize("gap", [None, 1.5])
def test_invalid_cluster_count_preserves_exported_parameters(page, panel, gap):
    open_ccf(page)
    if panel == "pd":
        page.locator("#interactive-inputs-selection- :text-is('Line')").click()
        page.locator("#pd-details- summary").click()
        ready = page.locator("#pd-plot-controls-div-")
    else:
        ccf_vineyard_input_selection_radio_on_locator(page).click()
        pv_details_locator(page).click()
        pv_granularity_input_locator(page).fill("2")
        ready = pv_prominence_label_locator(page)
    page.locator(f"#compute-{panel}-button-").click()
    expect(ready).to_be_visible(timeout=15000)
    page.locator(f"#display-parameter-selection-{panel}- :text-is('On')").click()
    button = page.locator(f"#export-parameters-button-{panel}-")
    assert export_from(page, button).status == 200
    saved = pi._chosen_parameters()
    assert saved["n_clusters"] == 1

    field = f"{panel}-gap-"
    page.evaluate(
        "([id, value]) => window.dash_clientside.set_props(id, {value})", [field, gap]
    )
    expect(page.locator(f"#{field}")).to_have_value("" if gap is None else str(gap))
    assert export_from(page, button).status == 204
    assert pi._chosen_parameters() == saved


@pytest.mark.parametrize("panel", ["ccf", "ri"])
def test_inverted_plot_bounds_show_warning_and_allow_retry(page, panel):
    open_ccf(page)
    if panel == "ri":
        extras = page.locator("#ccf-extras-")
        extras.evaluate("element => element.parentElement.hidden = false")
        extras.locator("summary").click()
        page.locator("#granularity-ri-").fill("4")
    minimum = page.locator("#min-dist-scale-")
    valid = minimum.input_value()
    minimum.fill(str(float(page.locator("#max-dist-scale-").input_value()) + 1))
    minimum.press("Tab")
    button = page.locator(f"#compute-{panel}-button-")
    button.click()
    warning = page.locator("#log-")
    expect(warning).to_contain_text("min_s must be smaller than max_s", timeout=8000)
    minimum.fill(valid)
    minimum.press("Tab")
    button.click()
    expect(warning).not_to_be_visible(timeout=15000)
    expect(ccf_controls_div_locator(page)).to_be_visible()


@pytest.mark.parametrize("granularity", ["1", "3"])
def test_odd_vineyard_defaults_to_line_one(page, granularity):
    open_ccf(page)
    ccf_vineyard_input_selection_radio_on_locator(page).click()
    pv_details_locator(page).click()
    pv_granularity_input_locator(page).fill(granularity)
    pv_compute_button_locator(page).click()
    expect(pv_prominence_label_locator(page)).to_be_visible(timeout=15000)
    pv_parameter_selection_radio_on_locator(page).click()
    expect(page.locator("#line-")).to_have_value("1")
    export_from(page, pv_export_parameters_button_locator(page))
    assert pi.cluster().shape == (100,)


@pytest.mark.parametrize("line", [0, 3, 1.5])
def test_invalid_vineyard_selection_cannot_export(page, line):
    open_ccf(page)
    ccf_vineyard_input_selection_radio_on_locator(page).click()
    pv_details_locator(page).click()
    pv_granularity_input_locator(page).fill("2")
    pv_compute_button_locator(page).click()
    expect(pv_prominence_label_locator(page)).to_be_visible(timeout=15000)
    pv_parameter_selection_radio_on_locator(page).click()
    with page.expect_response(
        lambda response: response.request.method == "POST"
        and (response.request.post_data_json or {}).get("output")
        == "..fixed-parameters-.data...stored-pd-by-pv-.data.."
    ) as selection:
        page.evaluate("line => window.dash_clientside.set_props('line-', {value: line})", line)
    assert selection.value.ok
    expect(page.locator("#line-")).to_have_value(str(line))
    export_from(page, pv_export_parameters_button_locator(page))
    assert pi._chosen_parameters() is None


def test_end_to_end(page: Page):

    # TODO: set timeout globally
    timeout_milliseconds = 180000

    page.goto(url, timeout=timeout_milliseconds)

    # ccf
    ccf_details_locator(page).click()
    ccf_granularity_input_locator(page).fill("4")

    expect(ccf_density_threshold_label_locator(page)).not_to_be_visible(timeout=timeout_milliseconds)
    expect(ccf_controls_div_locator(page)).not_to_be_visible(timeout=timeout_milliseconds)
    ccf_compute_button_locator(page).click()
    expect(ccf_density_threshold_label_locator(page)).to_be_visible(timeout=timeout_milliseconds)
    expect(ccf_controls_div_locator(page)).to_be_visible(timeout=timeout_milliseconds)

    expect(ccf_1st_line_start_label_locator(page)).not_to_be_visible(timeout=timeout_milliseconds)
    ccf_vineyard_input_selection_radio_on_locator(page).click(timeout=timeout_milliseconds)
    expect(ccf_1st_line_start_label_locator(page)).to_be_visible(timeout=timeout_milliseconds)

    # pv
    pv_details_locator(page).click()
    pv_granularity_input_locator(page).fill("2")

    expect(pv_prominence_label_locator(page)).not_to_be_visible(timeout=timeout_milliseconds)
    pv_compute_button_locator(page).click()
    expect(pv_prominence_label_locator(page)).to_be_visible(timeout=timeout_milliseconds)

    expect(pv_parameter_selection_locator(page)).not_to_be_visible(timeout=timeout_milliseconds)
    pv_parameter_selection_radio_on_locator(page).click()
    expect(pv_parameter_selection_locator(page)).to_be_visible(timeout=timeout_milliseconds)

    assert pi._chosen_parameters() is None
    export_from(page, pv_export_parameters_button_locator(page))
    params = pi._chosen_parameters()

    assert params["n_clusters"] == default_params["n_clusters"]
    np.testing.assert_almost_equal(
        np.array(params["start"]), np.array(default_params["start"])
    )
    np.testing.assert_almost_equal(
        np.array(params["end"]), np.array(default_params["end"])
    )
