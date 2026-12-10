import streamlit as st
import pandas as pd
import random

from calculator import (
    CellConfig, run_simulation, format_console_report,
    NR_BANDS, band_bw_options, get_n_size_grid,   # справочник диапазонов NR (TS 38.101-1)
    SCENARIOS,                                    # пресеты сценариев (город, мероприятие, село итд)
    TRAFFIC_SERVICES, service_payload_pools,      # сервисы и их пакеты DL/UL
    plot_resource_grid_heatmap, plot_users_dynamics, plot_mcs_histogram,
    plot_re_level_grid,      # RE-level визуализация одного TTI
    plot_soc_load_diagram,   # SoC-схема: нагрузка блоков через Shared RAM / AXI4
    plot_axi_waterfall,      # накопление нагрузки на шину по конвейеру
    DEFAULT_BLOCK_SPEEDS_GBPS,
    AXI_PIPELINE_ORDER,   # порядок блоков конвейера (таблица, схема SoC, waterfall)
)

st.set_page_config(page_title="5G NR Hardware Load Calculator", layout="wide")
st.title("Калькулятор аппаратной нагрузки 5G NR PHY")

# Хелперы для карточек вкладки «консоль/метрики»

def _fmt_int(x):
    """Целое с разделителями-пробелами: 26054 -> '26 054'."""
    return f"{x:,.0f}".replace(",", " ")

def _block_table_df(metrics, config):
    """Таблица быстродействия блоков конвейера (DataFrame для st.dataframe)."""
    stage_stats = metrics["stage_stats"]
    speeds = metrics["block_speeds_gbps"]
    num_ttis = metrics["num_ttis"]
    tti_sec = config.tti_duration_ms / 1000.0
    pdcch_stats = metrics.get("stage_stats_pdcch") or {}
    order = [s for s in AXI_PIPELINE_ORDER if s in stage_stats]
    order += [s for s in stage_stats if s not in order]
    rows = []
    for stage in order:
        s = stage_stats[stage]
        req = ((s["read"] + s["write"]) / num_ttis / tti_sec) / 1e9
        peak_req = (s.get("peak", 0) / tti_sec) / 1e9
        sp = speeds.get(stage, 5.0)
        p = pdcch_stats.get(stage)
        tot = s["read"] + s["write"]
        pdcch_share = (p["read"] + p["write"]) / tot * 100 if p and tot > 0 else 0.0
        rows.append({
            "Блок": stage,
            "Чтение КБ/TTI": s["read"] / num_ttis / 1024,
            "Запись КБ/TTI": s["write"] / num_ttis / 1024,
            "Треб. ГБ/с": req,
            "Есть ГБ/с": sp,
            "Загрузка %": req / sp * 100 if sp > 0 else float("inf"),
            "Пик %": peak_req / sp * 100 if sp > 0 else float("inf"),
            "PDCCH %": pdcch_share,
        })
    return pd.DataFrame(rows)

def _style_block_table(df):
    """Подсветка строк таблицы блоков по загрузке (цвета — как на SoC-схеме)."""
    def _row_color(row):
        u = row["Загрузка %"] / 100.0
        color = "#c8e6c9" if u < 0.5 else ("#fff3c4" if u < 0.8 else "#ffcdd2")
        return [f"background-color: {color}; color: #1a1a1a;"] * len(row)
    return (df.style
            .hide(axis="index")
            .apply(_row_color, axis=1)
            .format({"Чтение КБ/TTI": "{:.1f}", "Запись КБ/TTI": "{:.1f}",
                     "Треб. ГБ/с": "{:.3f}", "Есть ГБ/с": "{:.2f}",
                     "Загрузка %": "{:.1f}", "Пик %": "{:.1f}", "PDCCH %": "{:.0f}"}))

# боковая панель
with st.sidebar:
    # кнопка запуска
    run_button = st.button("Запустить симуляцию", type="primary", use_container_width=True)
    st.header("Параметры конфигурации")
    # пресеты сценариев выставляют сразу всю конфигурацию (RF + абоненты + трафик).
    # "Свой (вручную)" - всё настраивается вручную
    scenario_names = ["Свой (вручную)"] + list(SCENARIOS)
    scenario = st.selectbox("Сценарий", scenario_names, index=0)
    preset = SCENARIOS[scenario] if scenario in SCENARIOS else None
    if preset:
        st.caption(preset["desc"])

    # каскад: band -> дуплекс (определяется диапазоном) -> SCS -> BW.
    # Невозможные комбинации просто не попадают в списки (TS 38.101-1).
    # На пресете конфигурация ниже блокируется (disabled), значения берутся из SCENARIOS.
    # Ключи виджетов привязаны к сценарию, чтобы при его смене значения гарантированно выставлялись заново (иначе Streamlit помнит старое состояние по ключу).
    locked = preset is not None

    band = st.selectbox("Диапазон (band)", list(NR_BANDS),
                        index=list(NR_BANDS).index(preset["band"] if preset else "n78"),
                        disabled=locked, key=f"band_{scenario}",
                        help="Диапазон задаёт режим дуплекса и допустимые SCS/полосы")
    band_info = NR_BANDS[band]
    duplex = band_info["duplex"]
    st.caption(f"{band}: {duplex}, {band_info['freq']}")

    scs_options = [s for s in band_info["scs"] if band_bw_options(band, s)]
    scs_default = preset["scs_khz"] if preset and preset["scs_khz"] in scs_options \
        else (30 if 30 in scs_options else scs_options[0])
    scs_khz = st.selectbox("SCS (нумерология), кГц", scs_options,
                           index=scs_options.index(scs_default),
                           disabled=locked, key=f"scs_{scenario}")

    available_bw = band_bw_options(band, scs_khz)
    bw_default = preset["bw_mhz"] if preset and preset["bw_mhz"] in available_bw else available_bw[-1]
    bw_mhz = st.selectbox("Полоса (BW), МГц", available_bw,
                          index=available_bw.index(bw_default),
                          disabled=locked, key=f"bw_{scenario}")

    tdd_pattern = "DDDSU"
    if duplex == "TDD":
        tdd_pattern = st.text_input("TDD slot-паттерн (D/U/S)",
                                    value=preset["tdd_pattern"] if preset else "DDDSU",
                                    disabled=locked, key=f"tdd_{scenario}",
                                    help="Строка из D/U/S длиной 5-10, минимум один D и один U")

    num_layers = st.selectbox("MIMO слои", [1, 2, 4],
                              index=[1, 2, 4].index(preset["num_layers"]) if preset else 0,
                              disabled=locked, key=f"mimo_{scenario}",
                              help="1 = SISO, 2 = 2x2, 4 = 4x4 MIMO: каждый слой - отдельный "
                                   "поток RE, растёт и скорость UE, и нагрузка на конвейер")

    # абоненты и трафик: на пресете берутся из SCENARIOS, вручную - из ползунков ниже.
    st.divider()
    with st.expander("Абоненты и трафик"):
        ue_start = st.slider("UE в начале симуляции", 1, 30,
                             value=preset["start_users"] if preset else 6,
                             disabled=locked, key=f"ue_start_{scenario}")
        ue_max = st.slider("Максимум UE в соте", 1, 30,
                           value=preset["max_users"] if preset else 15,
                           disabled=locked, key=f"ue_max_{scenario}")
        ue_prb_cap = st.slider("Лимит PRB на одного UE", 1, 273,
                               value=preset["max_prb_per_ue"] if preset else 40,
                               disabled=locked, key=f"ue_prb_{scenario}",
                               help="Чтобы всем хватило места в сетке")
        ue_snr = st.slider("Диапазон SNR абонентов, дБ", 0.0, 30.0,
                           value=preset["snr_range"] if preset else (10.0, 25.0),
                           disabled=locked, key=f"ue_snr_{scenario}")

        # сервисы трафика вместо ручных размеров пакетов: каждый сервис несёт свои
        # типовые пакеты DL/UL (модель трафика вместо случайных чисел для тестов)
        ue_services = st.multiselect(
            "Сервисы трафика", list(TRAFFIC_SERVICES),
            default=list(preset["services"]) if preset else ["Веб и мессенджеры"],
            disabled=locked, key=f"ue_srv_{scenario}",
            help="Типовые сервисы и их характерные размеры пакетов - см. подпись под списком")
        dl_pool, ul_pool = service_payload_pools(ue_services or ["Веб и мессенджеры"])
        st.caption("Пул пакетов: DL " + ", ".join(f"{b} Б" for b in dl_pool)
                   + " · UL " + ", ".join(f"{b} Б" for b in ul_pool))

    # ue_cfg для CellConfig. на пресете - из SCENARIOS, вручную - из виджетов.
    # Пулы пакетов DL/UL в обоих случаях разворачиваются из сервисов через service_payload_pools
    # users_change_prob вручную не настраивается - дефолт CellConfig
    if preset:
        ue_cfg = {k: preset[k] for k in
                  ("start_users", "min_users", "max_users", "max_prb_per_ue",
                   "users_change_prob", "snr_range") if k in preset}
        ue_cfg["payload_dl_options"], ue_cfg["payload_ul_options"] = \
            service_payload_pools(preset["services"])
    else:
        ue_cfg = dict(start_users=ue_start, max_users=ue_max, max_prb_per_ue=ue_prb_cap,
                      snr_range=ue_snr,
                      payload_dl_options=dl_pool, payload_ul_options=ul_pool)

    st.divider()
    num_sim_ttis = st.slider("Длительность симуляции, TTI", 500, 50000, 6000, step=500,
                             help="Длинная симуляция даёт точнее средние, но считается дольше "
                                  "(50 000 TTI ~ 50 секунд)")

    st.caption(f"≈ {num_sim_ttis * (1.0/(scs_khz/15)) / 1000:.2f} сек реального времени")

    # сколько PRB показывать в RE-level визуализации
    st.divider()
    st.subheader("RE-level визуализация")
    # максимум ползунка зависит от текущей конфигурации (n_size_grid уже известен)
    grid_prb_now = get_n_size_grid(bw_mhz, scs_khz)
    re_max_prb = st.slider(
        "Сколько PRB показать в RE-level графике",
        min_value=10, max_value=max(10, (grid_prb_now // 10) * 10),
        value=min(50, (grid_prb_now // 10) * 10), step=10,
        help=f"В текущей сетке {grid_prb_now} PRB. Показывать все - картинка "
             "слишком вытянутая, поэтому по умолчанию первые 50 PRB."
    )

    # ёмкость шины и скорость каждого блока конвейера
    st.divider()
    with st.expander("Быстродействие SoC, ГБ/с"):
        st.caption("Ёмкость AXI4-шины и скорость каждого блока. "
                   "По постановке у QAM mapper и Gridmapper она ниже, чем у шины.")
        axi_bus_capacity = st.number_input(
            "Ёмкость шины AXI", min_value=0.5, max_value=100.0,
            value=7.5, step=0.5, help="Пропускная способность AXI4 / Shared RAM")
        block_speeds = {}
        for _stage, _default in DEFAULT_BLOCK_SPEEDS_GBPS.items():
            block_speeds[_stage] = st.number_input(
                _stage, min_value=0.1, max_value=50.0,
                value=float(_default), step=0.5,
                help=f"Быстродействие блока '{_stage}' конвейера")

# запуск симул
if run_button:
    try:
        config = CellConfig(band=band, bw_mhz=bw_mhz, scs_khz=scs_khz,
                            tdd_pattern=tdd_pattern, num_layers=num_layers, **ue_cfg)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    with st.spinner(f"Идёт симуляция ({num_sim_ttis} TTI)..."):
        df, metrics = run_simulation(config, num_sim_ttis,
                                     axi_bus_capacity_gbps=axi_bus_capacity,
                                     block_speeds_gbps=block_speeds)

    st.session_state["df"] = df
    st.session_state["metrics"] = metrics
    st.session_state["config"] = config
    st.session_state["report"] = format_console_report(df, metrics, config)
    st.session_state["re_max_prb"] = re_max_prb
    # Сбрасываем выбранный TTI - после новой симуляции покажем самый загруженный
    st.session_state.pop("re_selected_tti", None)

# вывод результатов
if "df" in st.session_state:
    df = st.session_state["df"]
    metrics = st.session_state["metrics"]
    config = st.session_state["config"]
    re_max_prb = st.session_state.get("re_max_prb", 50)  

    # верхние карточки

    c1, c2, c3 = st.columns(3)
    c1.metric("Cell DL Throughput", f"{metrics['cell_throughput_mbps']:.2f} Мбит/с")
    c2.metric("AXI утилизация (средняя)", f"{metrics['bus_util_avg_pct']:.1f} %",
              help=f"От ёмкости шины {metrics['axi_bus_capacity_gbps']} ГБ/с")
    c3.metric("AXI утилизация (пик)", f"{metrics['bus_util_peak_pct']:.1f} %")

    tab_console, tab_soc, tab_charts, tab_table = st.tabs(
        ["Консоль / метрики", "SoC-схема AXI", "Графики", "Полная таблица"])

    with tab_console:
    
        # Пропускная способность соты
        with st.container(border=True):
            st.caption("Пропускная способность соты (DL)")
            t1, t2 = st.columns(2)
            t1.metric("Средний объём / TTI", f"{metrics['avg_kb_per_tti']:.2f} КБ")
            t2.metric("Пиковый объём / TTI", f"{metrics['max_kb_per_tti']:.2f} КБ")

        # Нагрузка AXI/SoC
        with st.container(border=True):
            st.caption("Нагрузка на шину AXI / SoC")
            a1, a2 = st.columns(2)
            a1.metric("AXI средняя / TTI", f"{metrics['axi_avg_per_tti']/1024:.1f} КБ")
            a2.metric("AXI пиковая / TTI", f"{metrics['axi_max_per_tti']/1024:.1f} КБ")
            st.caption("Быстродействие блоков конвейера (среднее за TTI). Цвет строки — загрузка: "
                       "зелёный < 50 %, жёлтый 50–80 %, красный > 80 %.")
            st.dataframe(_style_block_table(_block_table_df(metrics, config)),
                         use_container_width=True)
            st.info(metrics["buffer_recommendation"])

        # HARQ
        with st.container(border=True):
            st.caption("HARQ (гибридный автоматический повтор)")
            q1, q2, q3 = st.columns(3)
            q1.metric("Транспортных блоков", _fmt_int(metrics['harq_tb_total']))
            q2.metric("Ретрансмиссий (RV1–RV3)", _fmt_int(metrics['harq_retx_total']))
            q3.metric("Отброшено после RV3", _fmt_int(metrics['harq_dropped']))
            q4, q5, q6 = st.columns(3)
            q4.metric("BLER первой передачи", f"{metrics['harq_bler_effective'] * 100:.1f} %")
            q5.metric("Ретрансмиссий на TB", f"{metrics['harq_avg_retx_per_tb']:.2f}")
            q6.metric("Soft buffer UL (пик)", _fmt_int(metrics['harq_buffer_max_bytes']) + " Б",
                      help=f"Средний: {_fmt_int(metrics['harq_buffer_avg_bytes'])} Б — нагрузка на SRAM приёмника gNB")

        # Статистика по абонентам
        with st.container(border=True):
            st.caption("Статистика по абонентам")
            st.dataframe(metrics["user_stats"], use_container_width=True)

        # Прежний консольный вывод калькулятора
        st.download_button(
            "Скачать текстовый отчёт калькулятора (.txt)",
            data=st.session_state["report"].encode("utf-8"),
            file_name="phy_console_report.txt", mime="text/plain")

    with tab_soc:
        st.subheader("SoC 5G Downlink: нагрузка блоков через Shared RAM / AXI4")
        st.caption(
            "Топология — Eth from DU → [Encoder LDPC | Encoder Polar] → "
            "общий QAM mapper → общий Gridmapper → Eth to RRU. Каждый блок читает и пишет в Shared RAM "
            "только через AXI4-шину; для блока показаны чтение (Ч), запись (З) в среднем за TTI, "
            "требуемая скорость против его быстродействия (настраивается в сайдбаре) и доля "
            "PDCCH-трафика. Цвет блока — загрузка: зелёный < 50%, жёлтый 50–80%, красный выше."
        )
        st.pyplot(plot_soc_load_diagram(metrics, config))

        st.subheader("Накопление нагрузки по конвейеру")
        st.caption(
            "Сколько байт каждый блок кладёт/забирает из Shared RAM и как с каждым блоком "
            "растёт суммарная нагрузка на шину (среднее за TTI). Штриховка — доля PDCCH: "
            "управляющий тракт идёт через те же блоки, что и данные, отдельный блок только "
            "у Polar-кодера."
        )
        st.pyplot(plot_axi_waterfall(metrics))

    with tab_charts:
        st.subheader("Resource Grid — распределение PRB между UE")
        best_tti = max(metrics["dl_scenario"], key=lambda t: sum(
            int(ue.format_prb.split('x')[0]) for ue in t.users))
        fig1 = plot_resource_grid_heatmap(best_tti, n_size_grid=config.n_size_grid)
        st.pyplot(fig1)

        # RE-level визуализация с выбором TTI
        st.subheader("RE-level Grid — детализация до поднесущих и символов")
        st.caption(
            "Каждая клетка = один Resource Element (1 поднесущая × 1 OFDM-символ). "
            "Чёрные столбцы — управляющий канал PDCCH (sym 0–1). "
            "Золотистый столбец — опорный сигнал DM-RS (sym 3). "
            "Цветные блоки — данные абонентов (PDSCH). "
            "Белый пунктир — ретрансмиссия HARQ (в легенде помечена RV)."
        )

        dl_scenario = metrics["dl_scenario"]
        num_ttis = len(dl_scenario)

        # самый загруженный TTI
        best_tti_idx = max(range(num_ttis), key=lambda i: sum(
            int(ue.format_prb.split('x')[0]) for ue in dl_scenario[i].users))

        # Инициализируем выбранное значение в session_state 
        if "re_selected_tti" not in st.session_state:
            st.session_state["re_selected_tti"] = best_tti_idx

        # первый TTI с ретрансмиссией - чтобы легко показать белые пунктирные рамки HARQ
        retx_tti_idx = next((i for i, t in enumerate(dl_scenario)
                             if any(u.is_retransmission for u in t.users)), None)

        # кнопки+- рисуем и обрабатываем до поля ввода, тогда number_input сразу показывает свежий номер
        col_num, col_info = st.columns([1.5, 1.0])
        col_j1, col_j2, col_j3 = st.columns([1.7, 1.7, 1.0])
        with col_j1:
            click_busy = st.button(f"Самый загруженный (#{best_tti_idx})",
                                   use_container_width=True)
        with col_j2:
            click_retx = st.button(
                f"С ретрансмиссией HARQ (#{retx_tti_idx})" if retx_tti_idx is not None
                else "Ретрансмиссий в этой симуляции нет",
                use_container_width=True, disabled=retx_tti_idx is None)
        with col_j3:
            click_rand = st.button("Случайный", use_container_width=True)

        if click_busy:
            st.session_state["re_selected_tti"] = best_tti_idx
        elif click_retx and retx_tti_idx is not None:
            st.session_state["re_selected_tti"] = retx_tti_idx
        elif click_rand:
            st.session_state["re_selected_tti"] = random.randrange(num_ttis)

        # номер TTI вводится напрямую. шаг по слотам - стрелками +- у самого поля
        with col_num:
            shown_tti = st.session_state["re_selected_tti"]
            manual_tti = st.number_input(
                f"Номер TTI (0…{num_ttis - 1})", min_value=0, max_value=num_ttis - 1,
                value=shown_tti, step=1)
            if manual_tti != shown_tti:
                st.session_state["re_selected_tti"] = int(manual_tti)

        with col_info:
            st.metric("Активных UE",
                      len(dl_scenario[st.session_state["re_selected_tti"]].users))

        st.caption(f"Всего сымитировано {num_ttis} TTI: листайте слоты стрелками +/- "
                   "у поля номера, прыгайте к интересным TTI кнопками или вводите номер напрямую.")

        # Финальное значение для отрисовки
        selected_tti = st.session_state["re_selected_tti"]

        try:
            fig_re = plot_re_level_grid(dl_scenario[selected_tti], config, max_prb=re_max_prb)
            st.pyplot(fig_re)
        except Exception as e:
            st.warning(f"Не удалось построить RE-level график: {e}")

        st.subheader("Динамика абонентов")
        st.caption(
            "Красная линия — сколько абонентов сейчас в соте (состав меняется редко: за один "
            "TTI группа 1-3 UE приходит/уходит с шансом users_change_prob). "
            "Синяя линия — сколько UE реально получило DL-аллокацию в TTI: "
            "в сетку PRB влезает разное число пакетов (случайные размеры пакетов, "
            "дрейф SNR -> MCS, лимит PRB на UE, занятые HARQ-процессы)."
        )
        fig2 = plot_users_dynamics(df, metrics["num_ttis"], config.tti_duration_ms,
                                   cell_users_per_tti=metrics.get("cell_users_per_tti"))
        st.pyplot(fig2)

        st.subheader("Распределение MCS (28 индексов)")
        fig3 = plot_mcs_histogram(df)
        st.pyplot(fig3)

    with tab_table:
        st.subheader("Полная таблица результатов")
        st.dataframe(df, use_container_width=True, height=500)

        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button("Скачать simulation_results.csv", data=csv_bytes,
                            file_name="simulation_results.csv", mime="text/csv")
else:
    st.info("Задайте параметры слева и нажмите «Запустить симуляцию»")
