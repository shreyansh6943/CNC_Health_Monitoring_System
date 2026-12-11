import html
import io
import os
import json
import re
import time
import ctypes
import platform
import tempfile
import struct
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px
from asyncua.sync import Client


# ---------------- HEIDENHAIN LSV-2 adapter ----------------
class HeidenhainLSV2Client:
    """Read verified live axis-position telemetry over LSV-2 in safe mode."""

    def __init__(self, ip: str, port: int = 19000, cache_dir: str | Path | None = None):
        self.ip = str(ip).strip()
        self.port = int(port)
        self.connected = False
        self.client = None
        self.cache_dir = Path(cache_dir) if cache_dir else Path(tempfile.gettempdir()) / "cnc_dashboard_heidenhain"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.tool_rows: list[dict[str, str]] = []
        self.pocket_rows: list[dict[str, str]] = []
        self.preset_files: dict[str, str] = {}
        self.blum_files: list[dict[str, str]] = []
        self.blum_reference_text: dict[str, str] = {}
        self.program_files: list[dict[str, str]] = []
        self.machine_parameters: dict[str, str] = {}
        self.system_parameters: dict[str, str] = {}
        self.controller_type = "Unknown"
        self.nc_software_version = "Unknown"

    @staticmethod
    def _parse_table(path: Path, expected_header: tuple[str, ...]) -> list[dict[str, str]]:
        """Parse HEIDENHAIN fixed-column tables while preserving blank fields.

        TOOL.T and TOOL_P.TCH are column-aligned text files. Splitting rows on
        whitespace loses empty columns and shifts values under the wrong headings.
        The header's character positions are therefore used as column boundaries.
        """
        if not path.is_file():
            return []
        lines = path.read_text(encoding="latin-1", errors="replace").splitlines()
        header_index = None
        header_line = ""
        for index, line in enumerate(lines):
            tokens = line.split()
            upper = tuple(token.upper() for token in tokens)
            if upper[:len(expected_header)] == expected_header:
                header_index = index
                header_line = line
                break
        if header_index is None:
            return []

        matches = list(re.finditer(r"\S+", header_line))
        columns = [match.group(0).upper() for match in matches]
        starts = [match.start() for match in matches]
        rows: list[dict[str, str]] = []
        for line in lines[header_index + 1:]:
            if not line.strip() or line.lstrip().startswith(";") or line.strip().upper().startswith("END "):
                continue
            first = line.split(maxsplit=1)[0]
            if not re.fullmatch(r"-?\d+", first):
                continue
            values = []
            for pos, column_start in enumerate(starts):
                column_end = starts[pos + 1] if pos + 1 < len(starts) else None
                values.append(line[column_start:column_end].strip() if column_start < len(line) else "")
            rows.append({column: values[pos] for pos, column in enumerate(columns)})
        return rows

    def connect(self) -> None:
        try:
            import pyLSV2
        except ImportError as exc:
            raise RuntimeError("pyLSV2 is not installed. Install it with: pip install pyLSV2") from exc

        self.client = pyLSV2.LSV2(hostname=self.ip, port=self.port, safe_mode=True)
        result = self.client.connect()
        if result is False:
            raise RuntimeError("LSV-2 connection was not established.")
        self.connected = True
        # These attributes are informational and may vary between pyLSV2 releases.
        versions = getattr(self.client, "versions", None)
        self.controller_type = str(
            getattr(versions, "control", None)
            or getattr(self.client, "control_type", None)
            or getattr(self.client, "controller_type", None)
            or "HEIDENHAIN controller"
        )
        self.nc_software_version = str(
            getattr(versions, "nc_sw", None)
            or getattr(self.client, "nc_software_version", None)
            or getattr(self.client, "software_version", None)
            or "Not exposed by this pyLSV2 session"
        )
        self.plc_version = str(getattr(versions, "plc", None) or "Unavailable")

    def read_axis_positions(self) -> dict[str, float]:
        """Read the controller's axis positions using documented R_RI 0x0015.

        This mirrors the successful standalone diagnostic: safe_mode stays on,
        INSPECT is used, and only a read-only R_RI request is sent.
        """
        if not self.connected or self.client is None:
            raise RuntimeError("HEIDENHAIN client is disconnected.")

        from pyLSV2 import const as lc

        if not self.client.login(lc.Login.INSPECT):
            raise RuntimeError("HEIDENHAIN INSPECT login was not accepted.")

        cmd = getattr(lc.CMD, "R_RI", None)
        response = getattr(lc.RSP, "S_RI", None)
        if cmd is None or response is None:
            raise RuntimeError("Installed pyLSV2 build does not expose R_RI/S_RI.")

        raw = self.client._send_recive(cmd, struct.pack("!H", 0x0015), response)
        if not isinstance(raw, (bytes, bytearray)):
            raise RuntimeError(f"No axis-position response from CNC: {raw!r}")

        payload = bytes(raw)
        # Observed iTNC 530 response: 2-byte axis count, count 2-byte axis
        # identifiers, then NUL-separated ASCII coordinates and axis labels.
        if len(payload) < 12:
            raise RuntimeError(f"Axis-position payload too short ({len(payload)} bytes).")

        try:
            axis_count = struct.unpack("!H", payload[:2])[0]
            if axis_count < 1 or axis_count > 12:
                raise ValueError(f"Unexpected axis count: {axis_count}")
            text_part = payload[2 + axis_count * 2:]
            tokens = [part.decode("ascii").strip() for part in text_part.split(b"\x00") if part]
            numeric = []
            labels = []
            for token in tokens:
                try:
                    numeric.append(float(token.replace(",", ".")))
                except ValueError:
                    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", token):
                        labels.append(token.upper())
            if len(numeric) < axis_count or len(labels) < axis_count:
                raise ValueError(
                    f"Could not decode {axis_count} axes (positions={numeric}, labels={labels})."
                )
            positions = numeric[:axis_count]
            axis_names = labels[-axis_count:]
            decoded = {f"{name}_Position": value for name, value in zip(axis_names, positions)}
            if not decoded:
                raise ValueError("No axis labels decoded.")
            return decoded
        except Exception as exc:
            raise RuntimeError(
                f"Could not decode HEIDENHAIN axis response ({len(payload)} bytes): {exc}"
            ) from exc

    def _download(self, remote_path: str, local_name: str) -> Path:
        if not self.connected or self.client is None:
            raise RuntimeError("HEIDENHAIN client is not connected.")
        local_path = self.cache_dir / local_name
        result = self.client.recive_file(remote_path, str(local_path), override_file=True)
        if result is not True or not local_path.is_file() or local_path.stat().st_size == 0:
            # Include the transfer result and local-file state so a genuine
            # controller/path/permission failure is diagnosable. override_file=True
            # is important because cached copies may already exist from an earlier run.
            exists = local_path.exists()
            size = local_path.stat().st_size if exists and local_path.is_file() else 0
            raise RuntimeError(
                f"LSV-2 transfer failed for {remote_path} "
                f"(returned {result!r}; local file exists={exists}, size={size} bytes). "
                "Check FILETRANSFER permission and the exact CNC file path."
            )
        return local_path

    def refresh_tool_data(self) -> None:
        """Download the two verified configuration files; no live PLC polling."""
        tool_path = self._download(r"TNC:\TOOL.T", "TOOL.T")
        pocket_path = self._download(r"TNC:\TOOL_P.TCH", "TOOL_P.TCH")
        self.tool_rows = self._parse_table(tool_path, ("T", "NAME"))
        self.pocket_rows = self._parse_table(pocket_path, ("P", "T", "ST", "F", "L", "PLC", "TNAME", "DOC"))

    def refresh_reference_data(self) -> None:
        """Collect read-only reference/configuration data; never execute NC programs."""
        if not self.connected or self.client is None:
            raise RuntimeError("HEIDENHAIN client is disconnected.")

        # Machine parameters previously confirmed readable with INSPECT.
        self.machine_parameters = {}
        for number in ("10", "20", "21", "1010.0", "1010.1", "1010.2"):
            try:
                self.machine_parameters[number] = str(self.client.get_machine_parameter(number))
            except Exception as exc:
                self.machine_parameters[number] = f"Read unavailable: {exc}"

        # Communication/PLC memory layout metadata, not live PLC values.
        self.system_parameters = {}
        try:
            params = getattr(self.client, "parameters", None)
            if params is None and hasattr(self.client, "_read_parameters"):
                params = self.client._read_parameters(force=True)
            if params is not None:
                for name in dir(params):
                    if name.startswith("_") and not name.startswith("__"):
                        try:
                            value = getattr(params, name)
                            if not callable(value):
                                self.system_parameters[name.lstrip("_")] = str(value)
                        except Exception:
                            pass
        except Exception as exc:
            self.system_parameters["read_status"] = f"Unavailable: {exc}"

        # Stored workpiece presets: snapshots only; no claim about active preset.
        self.preset_files = {}
        for filename in ("PRESET.PR", "PRESET2.PR", "PRESET3.PR"):
            try:
                local = self._download(rf"TNC:\{filename}", filename)
                self.preset_files[filename] = local.read_text(encoding="latin-1", errors="replace")
            except Exception as exc:
                self.preset_files[filename] = f"Could not read {filename}: {exc}"

        # Read-only index of stored NC programs and BLUM support files.
        # Directory APIs vary slightly by pyLSV2 version; failures are reported, not fatal.
        self.program_files, self.blum_files = [], []
        self.blum_reference_text = {}
        if hasattr(self.client, "change_directory") and hasattr(self.client, "directory_content"):
            for remote_dir, target in ((r"TNC:\PROGRAMS", self.program_files), (r"TNC:\BLUM", self.blum_files)):
                try:
                    self.client.change_directory(remote_dir)
                    for entry in self.client.directory_content():
                        target.append({
                            "Name": str(getattr(entry, "name", "")),
                            "Size (bytes)": str(getattr(entry, "size", "")),
                            "Directory": remote_dir,
                        })
                except Exception as exc:
                    target.append({"Name": "Directory listing unavailable", "Details": str(exc), "Directory": remote_dir})
            # Download selected BLUM support files strictly as text for inspection.
            # They are never passed to the CNC for execution.
            for filename in ("IDENTIFY.H", "TOOLSETTING.H", "T_SIGNAL.H", "S_PARA.H", "S_RUNOUT.H", "E_588.TAB"):
                try:
                    local = self._download(rf"TNC:\BLUM\{filename}", f"BLUM_{filename}")
                    self.blum_reference_text[filename] = local.read_text(encoding="latin-1", errors="replace")
                except Exception as exc:
                    self.blum_reference_text[filename] = f"Could not read {filename}: {exc}"
            try:
                self.client.change_directory("TNC:\\")
            except Exception:
                pass

    def read_data(self) -> tuple[dict[str, Any], dict[str, str]]:
        """Return controller metadata only; tool tables are configuration snapshots."""
        if not self.connected:
            raise RuntimeError("HEIDENHAIN client is disconnected.")
        return {
            "Heidenhain_Controller": self.controller_type,
            "Heidenhain_NC_Software": self.nc_software_version,
            "Heidenhain_PLC_Version": getattr(self, "plc_version", "Unavailable"),
        }, {}

    def disconnect(self) -> None:
        if self.client is not None:
            try:
                self.client.disconnect()
            finally:
                self.client = None
                self.connected = False

# ---------------- Dashboard configuration ----------------

APP_DIR = Path(__file__).resolve().parent
MAPPING_FILE = APP_DIR / "configuration" / "node_mapping.json"
CUSTOM_FILE = APP_DIR / "configuration" / "custom_nodes.json"
FANUC_CUSTOM_FILE = APP_DIR / "configuration" / "fanuc_custom_parameters.json"
HISTORY_DIR = APP_DIR / "data_history"

def persist_sample(row, manufacturer, endpoint):
    """Append one successful read-only sample to a per-machine CSV archive."""
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^A-Za-z0-9_-]+", "_", f"{manufacturer}_{endpoint}").strip("_")[:100]
    path = HISTORY_DIR / f"{safe_id or 'cnc_machine'}_history.csv"
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
    return path

PARAMETERS = {
    "Axis monitoring": [
        ("Axis_Speed", "Axis Speed"),
        ("Axis_Load_Percent", "Maximum Axis Load (%)"),
        ("X_Axis_Load_Percent", "X Axis Load (%)"),
        ("Y_Axis_Load_Percent", "Y Axis Load (%)"),
        ("Z_Axis_Load_Percent", "Z Axis Load (%)"),
        ("Axis_Motor_Temperature", "Maximum Servo Motor Temperature (°C)"),
        ("X_Axis_Motor_Temperature", "X Servo Motor Temperature (°C)"),
        ("Y_Axis_Motor_Temperature", "Y Servo Motor Temperature (°C)"),
        ("Z_Axis_Motor_Temperature", "Z Servo Motor Temperature (°C)"),
        ("X_Axis_Pulsecoder_Temperature", "X Pulsecoder Temperature (°C)"),
        ("Y_Axis_Pulsecoder_Temperature", "Y Pulsecoder Temperature (°C)"),
        ("Z_Axis_Pulsecoder_Temperature", "Z Pulsecoder Temperature (°C)"),
        ("Axis_Motor_Power", "Axis Motor Power"),
    ],
    "Spindle monitoring": [
        ("Spindle_RPM", "Spindle RPM"),
        ("Spindle_Load_Percent", "Spindle Load"),
        ("Spindle_Override", "Spindle Override"),
        ("Spindle_Motor_Temperature", "Spindle Motor Temperature"),
        ("Spindle_Motor_Power", "Spindle Motor Power"),
    ],
    "Machine operation": [
        ("Machine_Mode", "Machine Mode"),
        ("Operation_Status", "Operation Status"),
        ("Main_Program", "Main Program"),
        ("Sub_Program", "Sub Program (when different from main)"),
        ("Tool_Number", "Tool Number"),
        ("Feed_Rate", "Feed Rate"),
        ("Feed_Override_Percent", "Feed Override"),
    ],
    "Alarms and safety": [
        ("Alarm_Status", "Alarm Status"),
        ("Active_Alarm_Number", "Active Alarm Number"),
        ("Active_Alarm_Message", "Active Alarm Message"),
        ("Emergency_Status", "Emergency Status"),
        ("Warning_Status", "Warning Status"),
        ("Alarm_History", "Alarm History"),
    ],
    "Production and energy": [
        ("Power_On_Time", "Power On Time"),
        ("Cycle_Time", "Cycle Time"),
        ("Parts_Count", "Parts Count"),
        ("Instantaneous_Power", "CNC-Reported Total Power (W)"),
        ("Energy_Consumption", "Accumulated Consumed Energy (kWh)"),
        ("Net_Energy", "Net Accumulated Energy (kWh)"),
        ("Regenerated_Energy", "Regenerated Energy (kWh)"),
    ],
}

# Only the three CNC manufacturers currently integrated and tested in this dashboard.
MACHINE_MODELS = {
    "Siemens": ["SINUMERIK 840D sl", "SINUMERIK 828D", "SINUMERIK ONE", "Other SINUMERIK"],
    "Fanuc": ["Series 0i-MF Plus", "Series 0i-TF", "Series 0i-F",
              "Series 30i/31i/32i-B", "Series 31i-B5", "Other FANUC"],
    "Heidenhain": ["TNC 530", "TNC 620", "TNC 640", "TNC 7", "Other Heidenhain"],
}

LIVE_MODE = "Live OPC UA"
FILE_MODE = "Uploaded file"
TIME_NAMES = {"timestamp", "timestamputc", "datetime", "time", "date"}
TOTAL_PARAMETERS = sum(len(group) for group in PARAMETERS.values())
CHART_KEYS = [
    "Axis_Speed", "Spindle_RPM", "Spindle_Load_Percent", "Axis_Load_Percent",
    "Feed_Rate", "Axis_Motor_Temperature", "Spindle_Motor_Temperature",
    "Energy_Consumption", "Instantaneous_Power", "Net_Energy", "Regenerated_Energy",
    "X_Axis_Load_Percent", "Y_Axis_Load_Percent",
    "Z_Axis_Load_Percent", "X_Axis_Motor_Temperature",
    "Y_Axis_Motor_Temperature", "Z_Axis_Motor_Temperature",
    "X_Axis_Pulsecoder_Temperature", "Y_Axis_Pulsecoder_Temperature",
    "Z_Axis_Pulsecoder_Temperature"
]

# Parameters not currently supported by a verified FANUC FOCAS read on the
# tested Series 0i-MF Plus are hidden only in the FANUC dashboard. They remain
# available for Siemens and other OPC UA machine brands.
FANUC_HIDDEN_PARAMETERS = {
    "Axis_Motor_Power",
    "Spindle_Override",
    "Spindle_Motor_Temperature",
    "Spindle_Motor_Power",
    "Sub_Program",
    "Warning_Status",
    "Alarm_History",
}

def parameters_for_manufacturer(manufacturer):
    # HEIDENHAIN's currently verified LSV-2 access provides controller metadata
    # and configuration files, not the dashboard's generic live CNC signals.
    # Do not show empty Siemens/FANUC-style parameter cards for HEIDENHAIN.
    if manufacturer == "Heidenhain":
        return {}
    if manufacturer != "Fanuc":
        return PARAMETERS
    return {
        section: [item for item in items if item[0] not in FANUC_HIDDEN_PARAMETERS]
        for section, items in PARAMETERS.items()
    }

st.set_page_config(
    page_title="CNC Monitoring Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Rajdhani:wght@500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    h1, h2, h3, [data-testid="stMetricValue"] { font-family: 'Rajdhani', 'Inter', sans-serif !important; }
    h1 { letter-spacing: 0.02em; }
    div[data-testid="stImage"] img { border-radius: 12px; }
    .stApp { background: #0b1220; color: #e5e7eb; }
    [data-testid="stSidebar"] { background: #111827; }
    h1 { font-size: 1.8rem !important; font-weight: 700 !important; padding-bottom: 0.25rem; }
    h3 { font-size: 1.1rem !important; font-weight: 600 !important; }
    div[data-testid="stMetric"] {
        background: #172235; border: 1px solid #334155;
        padding: 12px 14px; border-radius: 10px; min-height: 82px;
    }
    div[data-testid="stMetricLabel"] p {
        font-size: 0.78rem !important; color: #94a3b8; font-weight: 500;
        text-transform: uppercase; letter-spacing: 0.03em;
    }
    div[data-testid="stMetricValue"] { font-size: 1.2rem !important; line-height: 1.35; }
    div[data-testid="stMetricValue"] > div {
        white-space: normal !important; overflow: visible !important;
        text-overflow: clip !important; word-break: break-word;
    }
    .section-title {
        font-size: 1.15rem; font-weight: 700; color: #dbeafe;
        padding: 8px 0 12px 0;
    }
    .small-muted { color: #94a3b8; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)


def _norm(text):
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


@st.cache_data(show_spinner=False)
def load_data_file(name, data):
    """Read a CSV/Excel file and map its columns to dashboard parameter keys."""
    buffer = io.BytesIO(data)
    raw = pd.read_csv(buffer) if name.lower().endswith(".csv") else pd.read_excel(buffer)
    lookup = {}
    for group in PARAMETERS.values():
        for key, label in group:
            lookup[_norm(key)] = key
            lookup[_norm(label)] = key
    time_col = next((c for c in raw.columns if _norm(c) in TIME_NAMES), None)
    rename, ignored = {}, []
    for col in raw.columns:
        if col == time_col:
            continue
        key = lookup.get(_norm(col))
        if key and key not in rename.values():
            rename[col] = key
        else:
            ignored.append(str(col))
    df = raw[[c for c in raw.columns if c in rename]].rename(columns=rename)
    has_time = time_col is not None
    if has_time:
        df.insert(0, "Timestamp", pd.to_datetime(raw[time_col], errors="coerce", utc=True))
    else:
        df.insert(0, "Timestamp", pd.date_range("2000-01-01", periods=len(df), freq="1s"))
    df = df.astype(object).where(df.notna(), None)
    return df, list(rename.values()), ignored, has_time


def load_custom_nodes():
    """Additional parameters: [{key, name, node_id, unit}, ...]."""
    try:
        data = json.loads(CUSTOM_FILE.read_text(encoding="utf-8"))
        return [
            c for c in data
            if isinstance(c, dict) and c.get("key") and c.get("name") and c.get("node_id")
        ]
    except Exception:
        return []


def save_custom_nodes(nodes):
    CUSTOM_FILE.parent.mkdir(parents=True, exist_ok=True)
    CUSTOM_FILE.write_text(json.dumps(nodes, indent=4), encoding="utf-8")


def load_fanuc_custom_parameters():
    """Load user-defined, read-only FANUC FOCAS diagnostic/macro parameters."""
    try:
        data = json.loads(FANUC_CUSTOM_FILE.read_text(encoding="utf-8"))
        allowed_methods = {"Diagnostic", "Macro Variable", "PMC Address"}
        cleaned = []
        for item in data:
            if not isinstance(item, dict) or not item.get("key") or not item.get("name"):
                continue
            if item.get("method") not in allowed_methods:
                continue
            cleaned.append(item)
        return cleaned
    except Exception:
        return []


def save_fanuc_custom_parameters(parameters):
    FANUC_CUSTOM_FILE.parent.mkdir(parents=True, exist_ok=True)
    FANUC_CUSTOM_FILE.write_text(json.dumps(parameters, indent=4), encoding="utf-8")


def load_mapping():
    if MAPPING_FILE.exists():
        try:
            return json.loads(MAPPING_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {key: "PASTE_NODE_ID" for group in PARAMETERS.values() for key, _ in group}


def disconnect_client():
    client = st.session_state.get("ua_client")
    if client is not None:
        try:
            client.disconnect()
        except Exception:
            pass

    heidenhain_client = st.session_state.get("heidenhain_client")
    if heidenhain_client is not None:
        try:
            heidenhain_client.disconnect()
        except Exception:
            pass

    fanuc_client = st.session_state.get("fanuc_client")
    if fanuc_client is not None:
        try:
            fanuc_client.disconnect()
        except Exception:
            pass

    st.session_state.ua_client = None
    st.session_state.fanuc_client = None
    st.session_state.heidenhain_client = None
    st.session_state.fanuc_tool_offset_result = None
    st.session_state.connected = False


def is_configured(node_id):
    return bool(node_id and node_id.strip() and node_id.strip() != "PASTE_NODE_ID")


def read_machine_data(client, mapping, custom_nodes=()):
    """Existing Siemens OPC UA read path. Kept unchanged."""
    values, errors = {}, {}
    targets = [
        (key, mapping.get(key, "PASTE_NODE_ID"))
        for group in PARAMETERS.values() for key, _label in group
    ]
    targets += [(c["key"], c["node_id"]) for c in custom_nodes]

    for key, node_id in targets:
        if not is_configured(node_id):
            values[key] = None
            errors[key] = "NodeId not configured"
            continue
        try:
            node = client.get_node(node_id.strip())
            values[key] = node.read_value()
        except Exception as exc:
            values[key] = None
            errors[key] = str(exc).splitlines()[0][:180]
    return values, errors


# FOCAS structures are module-level to avoid nested-class scope/name errors.
class LOADELM(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_long),
        ("dec", ctypes.c_short),
        ("unit", ctypes.c_short),
        ("name", ctypes.c_char),
        ("suff1", ctypes.c_char),
        ("suff2", ctypes.c_char),
        ("reserve", ctypes.c_char),
    ]


class ODBSVLOAD(ctypes.Structure):
    _fields_ = [("svload", LOADELM * 8)]


class ODBSPLOAD(ctypes.Structure):
    _fields_ = [
        ("spload", LOADELM * 4),
        ("spspeed", LOADELM * 4),
    ]


class ODBEXEPRG(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char * 36),
        ("o_num", ctypes.c_long),
    ]


class ODBPRO(ctypes.Structure):
    _fields_ = [
        ("dummy", ctypes.c_short * 2),
        ("data", ctypes.c_short),   # program currently executing
        ("mdata", ctypes.c_short),  # main program number
    ]


class IODBTIME(ctypes.Structure):
    # FOCAS IODBTIME uses 32-bit LONG fields on the Windows target.
    _fields_ = [
        ("minute", ctypes.c_int32),
        ("msec", ctypes.c_int32),
    ]


class IODBSGNL(ctypes.Structure):
    _fields_ = [
        ("datano", ctypes.c_short),
        ("type", ctypes.c_short),
        ("mode", ctypes.c_short),
        ("hndl_ax", ctypes.c_short),
        ("hndl_mv", ctypes.c_short),
        ("rpd_ovrd", ctypes.c_short),
        ("jog_ovrd", ctypes.c_short),
        ("feed_ovrd", ctypes.c_short),
        ("spdl_ovrd", ctypes.c_short),
        ("blck_del", ctypes.c_short),
        ("sngl_blck", ctypes.c_short),
        ("machn_lock", ctypes.c_short),
        ("dry_run", ctypes.c_short),
        ("mem_prtct", ctypes.c_short),
        ("feed_hold", ctypes.c_short),
    ]


class ODBALMMSG(ctypes.Structure):
    _fields_ = [
        ("alm_no", ctypes.c_long),
        ("type", ctypes.c_short),
        ("axis", ctypes.c_short),
        ("dummy", ctypes.c_short),
        ("msg_len", ctypes.c_short),
        ("alm_msg", ctypes.c_char * 32),
    ]


class ODBM(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("datano", ctypes.c_short),
        ("dummy", ctypes.c_short),
        ("mcr_val", ctypes.c_int32),
        ("dec_val", ctypes.c_short),
    ]


class ODBDGN_VALUE(ctypes.Union):
    _fields_ = [
        ("cdata", ctypes.c_int8),
        ("ubyte", ctypes.c_uint8),
        ("idata", ctypes.c_int16),
        ("ldata", ctypes.c_int32),
        ("fdata", ctypes.c_float),
    ]


class ODBDGN(ctypes.Structure):
    _anonymous_ = ("value",)
    _fields_ = [
        ("datano", ctypes.c_int16),
        ("type", ctypes.c_int16),  # low byte identifies the axis on this controller
        ("value", ODBDGN_VALUE),
    ]


# Verified position structures from the successful standalone axis-speed test.
class POSELM(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_long),
        ("dec", ctypes.c_short),
        ("unit", ctypes.c_short),
        ("disp", ctypes.c_short),
        ("name", ctypes.c_char),
        ("suff", ctypes.c_char),
    ]


class ODBPOS(ctypes.Structure):
    _fields_ = [
        ("abs", POSELM),
        ("mach", POSELM),
        ("rel", POSELM),
        ("dist", POSELM),
    ]


class FanucFocasClient:
    """Read-only FANUC FOCAS2 Ethernet adapter for the tested 0i-MF Plus."""

    class ODBACT(ctypes.Structure):
        _fields_ = [
            ("dummy", ctypes.c_short * 2),
            ("data", ctypes.c_int32),
        ]

    class ODBST(ctypes.Structure):
        _fields_ = [
            ("hdck", ctypes.c_short),
            ("tmmode", ctypes.c_short),
            ("aut", ctypes.c_short),
            ("run", ctypes.c_short),
            ("motion", ctypes.c_short),
            ("mstb", ctypes.c_short),
            ("emergency", ctypes.c_short),
            ("alarm", ctypes.c_short),
            ("edit", ctypes.c_short),
        ]

    class ODBTOFS(ctypes.Structure):
        # Layout verified by the standalone cnc_rdtofs() test on the tested
        # FANUC 0i-MF Plus: 2-byte number, 2-byte type, 4-byte data.
        _fields_ = [
            ("datano", ctypes.c_short),
            ("type", ctypes.c_short),
            ("data", ctypes.c_int32),
        ]

    def __init__(self, ip, port=8193, dll_path=""):
        if platform.system() != "Windows":
            raise RuntimeError("FANUC FOCAS currently requires Windows.")

        self.ip = str(ip).strip()
        self.port = int(port)
        self.connected = False
        self.handle = ctypes.c_ushort(0)
        self._dll_directory_handle = None
        self._optional_functions = {}
        self._previous_axis_positions = None
        self._previous_axis_time = None
        self.axis_speed_unit = None
        self.axis_names = {1: "X", 2: "Y", 3: "Z"}

        raw_path = (dll_path or "").strip().strip('"').strip()
        candidates = []
        dll_names = (
            "Fwlib64.dll", "fwlib64.dll", "Fwlibe64.dll", "fwlibe64.dll",
            "Fwlib30i64.dll", "fwlib30i64.dll",
        )

        # Explicit path remains supported for troubleshooting, but normal use
        # automatically discovers the DLL beside the dashboard or in common
        # FOCAS/DLL folders. Dependent FANUC DLLs are expected beside the main DLL.
        search_dirs = []
        if raw_path:
            supplied = Path(os.path.expandvars(os.path.expanduser(raw_path))).resolve()
            if supplied.is_dir():
                search_dirs.append(supplied)
                candidates.extend(supplied / name for name in dll_names)
            else:
                search_dirs.append(supplied.parent)
                candidates.append(supplied)
        else:
            roots = [APP_DIR, Path.cwd(), APP_DIR.parent]
            for root in roots:
                for folder in (root, root / "focas", root / "FOCAS", root / "dll", root / "DLLs", root / "lib"):
                    if folder.is_dir() and folder not in search_dirs:
                        search_dirs.append(folder)
            # Search the dashboard directory tree to a limited depth. This
            # supports DLLs stored in a project subfolder without scanning the
            # entire drive on every connection attempt.
            for root in (APP_DIR,):
                if root.is_dir():
                    root_depth = len(root.parts)
                    for current, dirs, files in os.walk(root):
                        current_path = Path(current)
                        depth = len(current_path.parts) - root_depth
                        dirs[:] = [d for d in dirs if d.lower() not in {".git", "__pycache__", ".venv", "venv", "node_modules"}]
                        if depth >= 4:
                            dirs[:] = []
                        if any(name.lower() in {n.lower() for n in dll_names} for name in files):
                            if current_path not in search_dirs:
                                search_dirs.append(current_path)
            # Common vendor installation locations and directories on PATH.
            for text_path in (
                os.environ.get("FOCAS_DLL_DIR", ""),
                os.environ.get("FANUC_FOCAS_DIR", ""),
                r"C:\FANUC\FOCAS2",
                r"C:\Program Files\FANUC\FOCAS2",
                r"C:\Program Files (x86)\FANUC\FOCAS2",
            ):
                if text_path:
                    folder = Path(os.path.expandvars(text_path))
                    if folder.is_dir() and folder not in search_dirs:
                        search_dirs.append(folder)
            for path_entry in os.environ.get("PATH", "").split(os.pathsep):
                if path_entry:
                    folder = Path(path_entry.strip('"'))
                    if folder.is_dir() and folder not in search_dirs:
                        search_dirs.append(folder)
            candidates.extend(folder / name for folder in search_dirs for name in dll_names)

        self.dll = None
        load_errors = []
        for dll_dir in search_dirs:
            try:
                if hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(str(dll_dir))
            except (AttributeError, OSError):
                pass

        for candidate in candidates:
            try:
                if candidate.is_file():
                    try:
                        self._dll_directory_handle = os.add_dll_directory(str(candidate.parent))
                    except (AttributeError, OSError):
                        pass
                    self.dll = ctypes.WinDLL(str(candidate))
                    self.dll_path = str(candidate)
                    break
                load_errors.append(f"{candidate}: file not found")
            except Exception as exc:
                load_errors.append(f"{candidate}: {exc}")

        if self.dll is None:
            bits = 64 if ctypes.sizeof(ctypes.c_void_p) == 8 else 32
            detail = " | ".join(load_errors[:5])
            raise RuntimeError(
                f"Could not load the FANUC FOCAS DLL. This Python is {bits}-bit. "
                "Enter the full path to Fwlib64.dll or the folder containing the FOCAS DLLs. "
                "Keep the dependent FANUC DLL files together. Loader details: " + detail
            )

        self._bind_required(
            "cnc_allclibhndl3",
            [ctypes.c_char_p, ctypes.c_ushort, ctypes.c_long,
             ctypes.POINTER(ctypes.c_ushort)]
        )
        self._bind_required("cnc_freelibhndl", [ctypes.c_ushort])
        self._bind_required("cnc_statinfo", [ctypes.c_ushort, ctypes.POINTER(self.ODBST)])
        self._bind_required("cnc_actf", [ctypes.c_ushort, ctypes.POINTER(self.ODBACT)])
        self._bind_required("cnc_acts", [ctypes.c_ushort, ctypes.POINTER(self.ODBACT)])

        self._bind_optional(
            "cnc_rdsvmeter",
            [ctypes.c_ushort, ctypes.POINTER(ctypes.c_short), ctypes.POINTER(ODBSVLOAD)]
        )
        self._bind_optional(
            "cnc_rdspmeter",
            [ctypes.c_ushort, ctypes.c_short, ctypes.POINTER(ctypes.c_short),
             ctypes.POINTER(ODBSPLOAD)]
        )
        self._bind_optional("cnc_exeprgname", [ctypes.c_ushort, ctypes.POINTER(ODBEXEPRG)])
        self._bind_optional("cnc_rdprgnum", [ctypes.c_ushort, ctypes.POINTER(ODBPRO)])
        self._bind_optional("cnc_rdtimer", [ctypes.c_ushort, ctypes.c_short, ctypes.POINTER(IODBTIME)])
        self._bind_optional(
            "cnc_rdopnlsgnl",
            [ctypes.c_ushort, ctypes.c_short, ctypes.POINTER(IODBSGNL)]
        )
        self._bind_optional(
            "cnc_rdalmmsg",
            [ctypes.c_ushort, ctypes.c_short, ctypes.POINTER(ctypes.c_short),
             ctypes.POINTER(ODBALMMSG)]
        )
        self._bind_optional(
            "cnc_rdmacro",
            [ctypes.c_ushort, ctypes.c_short, ctypes.c_short, ctypes.POINTER(ODBM)]
        )
        # Read-only PMC range access. No PMC write function is bound anywhere.
        self._bind_optional(
            "pmc_rdpmcrng",
            [ctypes.c_ushort, ctypes.c_short, ctypes.c_short,
             ctypes.c_ushort, ctypes.c_ushort, ctypes.c_ushort, ctypes.c_void_p]
        )
        self._bind_optional(
            "cnc_alarm2",
            [ctypes.c_ushort, ctypes.POINTER(ctypes.c_int32)]
        )
        self._bind_optional(
            "cnc_diagnoss",
            [ctypes.c_ushort, ctypes.c_short, ctypes.c_short, ctypes.c_short,
             ctypes.POINTER(ODBDGN)]
        )
        self._bind_optional(
            "cnc_rdposition",
            [ctypes.c_ushort, ctypes.c_short, ctypes.POINTER(ctypes.c_short),
             ctypes.POINTER(ODBPOS)]
        )
        # Read-only tool offset access. Signature and structure were verified
        # independently against Tool 17 on the tested 0i-MF Plus.
        self._bind_optional(
            "cnc_rdtofs",
            [ctypes.c_ushort, ctypes.c_short, ctypes.c_short,
             ctypes.c_short, ctypes.POINTER(self.ODBTOFS)]
        )

        self._open_handle()

    def _bind_required(self, name, argtypes):
        fn = getattr(self.dll, name, None)
        if fn is None:
            raise RuntimeError(f"The loaded FOCAS DLL does not export required function {name}.")
        fn.argtypes = argtypes
        fn.restype = ctypes.c_short

    def _bind_optional(self, name, argtypes):
        fn = getattr(self.dll, name, None)
        if fn is not None:
            fn.argtypes = argtypes
            fn.restype = ctypes.c_short
        self._optional_functions[name] = fn

    @staticmethod
    def _check(code, operation):
        if int(code) != 0:
            raise RuntimeError(f"{operation} failed; FOCAS return code: {int(code)}")

    def _open_handle(self):
        new_handle = ctypes.c_ushort(0)
        rc = self.dll.cnc_allclibhndl3(
            self.ip.encode("ascii"), self.port, 10, ctypes.byref(new_handle)
        )
        self._check(rc, "FOCAS connection")
        if not new_handle.value:
            raise RuntimeError("FOCAS returned success but supplied an invalid zero handle.")
        self.handle = new_handle
        self.connected = True

    def _reopen_handle(self):
        old_handle = int(self.handle.value)
        if old_handle:
            try:
                self.dll.cnc_freelibhndl(old_handle)
            except Exception:
                pass
        self.connected = False
        self._open_handle()
        # A new connection needs a fresh pair of position samples.
        self._previous_axis_positions = None
        self._previous_axis_time = None

    def _read_with_handle_retry(self, function, *args):
        """Run a FOCAS read and retry once after EW_HANDLE (-8)."""
        rc = function(int(self.handle.value), *args)
        if int(rc) == -8:
            self._reopen_handle()
            rc = function(int(self.handle.value), *args)
        return int(rc)

    @staticmethod
    def _position_value(item):
        if item.dec >= 0:
            return item.data / (10 ** item.dec)
        return item.data * (10 ** abs(item.dec))

    @staticmethod
    def _axis_unit_text(unit):
        return {0: "mm/min", 1: "inch/min", 2: "deg/min"}.get(
            int(unit), f"unit {int(unit)}"
        )

    def _read_axis_speed(self, values, errors):
        """Estimate per-axis live speed from consecutive read-only position samples.

        Keep a numeric value available for the dashboard at all times. When the
        machine is stationary, report 0.0 rather than None. If one position
        sample fails, retain the last valid speed until the next good sample.
        """
        fn = self._optional_functions.get("cnc_rdposition")
        if fn is None:
            # Do not erase the last good speed because an optional symbol is absent.
            if hasattr(self, "axis_speed_last_value"):
                values["Axis_Speed"] = self.axis_speed_last_value
                errors.pop("Axis_Speed", None)
            else:
                values["Axis_Speed"] = 0.0
                self.axis_speed_unit = "mm/min"
                self.axis_speed_by_axis = {"X": 0.0, "Y": 0.0, "Z": 0.0}
            return

        axis_count = ctypes.c_short(8)
        positions = (ODBPOS * 8)()
        rc = self._read_with_handle_retry(
            fn, 1, ctypes.byref(axis_count), positions
        )
        if rc != 0:
            if hasattr(self, "axis_speed_last_value"):
                values["Axis_Speed"] = self.axis_speed_last_value
                errors["Axis_Speed"] = (
                    f"Position sample temporarily unavailable (FOCAS {rc}); "
                    "showing last valid speed"
                )
            else:
                values["Axis_Speed"] = 0.0
                self.axis_speed_unit = "mm/min"
                self.axis_speed_by_axis = {"X": 0.0, "Y": 0.0, "Z": 0.0}
                errors["Axis_Speed"] = (
                    f"Waiting for first valid position sample (FOCAS {rc})"
                )
            return

        current_positions = {}
        for index in range(max(0, min(axis_count.value, 8))):
            item = positions[index].mach
            axis_name = item.name.decode("ascii", errors="replace").strip("\\x00")
            if not axis_name:
                continue
            current_positions[axis_name] = {
                "position": self._position_value(item),
                "unit": int(item.unit),
            }

        if not current_positions:
            if hasattr(self, "axis_speed_last_value"):
                values["Axis_Speed"] = self.axis_speed_last_value
            else:
                values["Axis_Speed"] = 0.0
                self.axis_speed_unit = "mm/min"
                self.axis_speed_by_axis = {"X": 0.0, "Y": 0.0, "Z": 0.0}
            errors["Axis_Speed"] = "No axis position sample; retaining last displayed speed"
            return

        current_time = time.perf_counter()
        if self._previous_axis_positions is None or self._previous_axis_time is None:
            self._previous_axis_positions = current_positions
            self._previous_axis_time = current_time
            self.axis_speed_by_axis = {
                axis: 0.0 for axis in ("X", "Y", "Z")
            }
            self.axis_speed_unit = self._axis_unit_text(
                next(iter(current_positions.values()))["unit"]
            )
            self.axis_speed_last_value = 0.0
            values["Axis_Speed"] = 0.0
            errors.pop("Axis_Speed", None)
            return

        elapsed = current_time - self._previous_axis_time
        if elapsed <= 0:
            values["Axis_Speed"] = getattr(self, "axis_speed_last_value", 0.0)
            return

        axis_speeds = []
        units_seen = set()
        for axis_name, current in current_positions.items():
            previous = self._previous_axis_positions.get(axis_name)
            if previous is None or current["unit"] != previous["unit"]:
                continue
            displacement = current["position"] - previous["position"]
            speed = abs(displacement / elapsed) * 60.0
            axis_speeds.append((axis_name, speed, current["unit"]))
            units_seen.add(current["unit"])

        self._previous_axis_positions = current_positions
        self._previous_axis_time = current_time

        if not axis_speeds:
            values["Axis_Speed"] = getattr(self, "axis_speed_last_value", 0.0)
            errors["Axis_Speed"] = "No comparable position samples; retaining last displayed speed"
            return

        dominant_unit = max(
            units_seen,
            key=lambda unit: sum(1 for x in axis_speeds if x[2] == unit)
        )
        comparable = [
            (axis, speed) for axis, speed, unit in axis_speeds
            if unit == dominant_unit
        ]
        # Keep the X/Y/Z values available even when an axis is stationary.
        by_axis = {axis: 0.0 for axis in ("X", "Y", "Z")}
        by_axis.update({axis: speed for axis, speed in comparable})
        self.axis_speed_by_axis = by_axis
        self.axis_speed_unit = self._axis_unit_text(dominant_unit)
        values["Axis_Speed"] = max((speed for _, speed in comparable), default=0.0)
        self.axis_speed_last_value = values["Axis_Speed"]
        errors.pop("Axis_Speed", None)

    @staticmethod
    def _load_value(item):
        decimals = int(item.dec)
        raw = int(item.data)
        if 0 <= decimals <= 9:
            return abs(raw) / (10 ** decimals)
        return abs(raw) * (10 ** abs(decimals))

    @staticmethod
    def _char_value(value):
        if isinstance(value, bytes):
            return value.decode("ascii", errors="replace").strip("\x00 ")
        if isinstance(value, int) and value:
            return chr(value)
        return ""

    def _read_axis_load(self, values, errors):
        fn = self._optional_functions.get("cnc_rdsvmeter")
        if fn is None:
            errors["Axis_Load_Percent"] = "cnc_rdsvmeter is not exported by this DLL"
            return
        count = ctypes.c_short(8)
        data = ODBSVLOAD()
        rc = self._read_with_handle_retry(fn, ctypes.byref(count), ctypes.byref(data))
        if rc != 0:
            errors["Axis_Load_Percent"] = f"FOCAS return code: {rc}"
            return

        readings = []
        names = {1: "X", 2: "Y", 3: "Z"}
        for index, item in enumerate(data.svload[:max(0, min(count.value, 8))], start=1):
            axis_name = self._char_value(item.name).upper() or names.get(index, f"Axis {index}")
            names[index] = axis_name
            value = self._load_value(item)
            readings.append(value)
            key = f"{axis_name}_Axis_Load_Percent" if axis_name in ("X", "Y", "Z") else None
            if key:
                values[key] = value
                errors.pop(key, None)

        self.axis_names = names
        if readings:
            values["Axis_Load_Percent"] = max(readings)
            errors.pop("Axis_Load_Percent", None)
        else:
            errors["Axis_Load_Percent"] = "No axis-load channels were returned"

    def _read_axis_temperatures(self, values, errors):
        fn = self._optional_functions.get("cnc_diagnoss")
        if fn is None:
            for axis in ("X", "Y", "Z"):
                errors[f"{axis}_Axis_Motor_Temperature"] = "cnc_diagnoss is not exported by this DLL"
                errors[f"{axis}_Axis_Pulsecoder_Temperature"] = "cnc_diagnoss is not exported by this DLL"
            return

        motor_values, pulsecoder_values = [], []
        for axis_index in (1, 2, 3):
            axis_name = self.axis_names.get(axis_index, {1: "X", 2: "Y", 3: "Z"}[axis_index])
            if axis_name not in ("X", "Y", "Z"):
                axis_name = {1: "X", 2: "Y", 3: "Z"}[axis_index]

            for diag_no, suffix, collected in (
                (308, "Motor", motor_values),
                (309, "Pulsecoder", pulsecoder_values),
            ):
                key = f"{axis_name}_Axis_{suffix}_Temperature"
                result = ODBDGN()
                rc = self._read_with_handle_retry(
                    fn, diag_no, axis_index, ctypes.sizeof(ODBDGN), ctypes.byref(result)
                )
                if rc == 0:
                    temperature = int(result.ubyte)
                    values[key] = temperature
                    errors.pop(key, None)
                    collected.append(temperature)
                else:
                    errors[key] = f"FOCAS diagnostic {diag_no} return code: {rc}"

        if motor_values:
            values["Axis_Motor_Temperature"] = max(motor_values)
            errors.pop("Axis_Motor_Temperature", None)
        else:
            errors["Axis_Motor_Temperature"] = "No servo motor temperature readings available"

    def _read_spindle_load(self, values, errors):
        fn = self._optional_functions.get("cnc_rdspmeter")
        if fn is None:
            errors["Spindle_Load_Percent"] = "cnc_rdspmeter is not exported by this DLL"
            return
        count = ctypes.c_short(4)
        data = ODBSPLOAD()
        # -1 was used in the standalone verification to request load and speed data.
        rc = self._read_with_handle_retry(fn, -1, ctypes.byref(count), ctypes.byref(data))
        if rc == 0 and count.value > 0:
            item = data.spload[0]
            values["Spindle_Load_Percent"] = self._load_value(item)
            errors.pop("Spindle_Load_Percent", None)
        else:
            errors["Spindle_Load_Percent"] = f"FOCAS return code: {rc}"

    def _read_main_program(self, values, errors):
        fn = self._optional_functions.get("cnc_exeprgname")
        if fn is None:
            errors["Main_Program"] = "cnc_exeprgname is not exported by this DLL"
            return
        data = ODBEXEPRG()
        rc = self._read_with_handle_retry(fn, ctypes.byref(data))
        if rc == 0:
            name = bytes(data.name).split(b"\x00", 1)[0].decode("ascii", errors="replace").strip()
            values["Main_Program"] = name or (f"O{data.o_num}" if data.o_num else None)
            errors.pop("Main_Program", None)
        else:
            errors["Main_Program"] = f"FOCAS return code: {rc}"

    def _read_program_numbers(self, values, errors):
        fn = self._optional_functions.get("cnc_rdprgnum")
        if fn is None:
            errors["Main_Program"] = "cnc_rdprgnum is not exported by this DLL"
            errors["Sub_Program"] = "cnc_rdprgnum is not exported by this DLL"
            return
        data = ODBPRO()
        rc = self._read_with_handle_retry(fn, ctypes.byref(data))
        if rc != 0:
            errors["Main_Program"] = f"cnc_rdprgnum return code: {rc}"
            errors["Sub_Program"] = f"cnc_rdprgnum return code: {rc}"
            return
        running = int(data.data)
        main = int(data.mdata)
        values["Main_Program"] = f"O{main}"
        if running != main:
            values["Sub_Program"] = f"O{running}"
        else:
            values["Sub_Program"] = "None (main program running)"
        errors.pop("Main_Program", None)
        errors.pop("Sub_Program", None)

    @staticmethod
    def _decode_timer_field(raw_value):
        # On the tested Series 0i-MF Plus, cnc_rdtimer returns each
        # 32-bit timer field with the meaningful 16-bit value in the
        # low-order bytes after byte-order correction. The standalone
        # read-only verification produced e.g. 0xB0020000 -> 688.
        value = ctypes.c_uint32(int(raw_value)).value
        return int.from_bytes(value.to_bytes(4, byteorder="little"), byteorder="big")

    @staticmethod
    def _format_duration(total_seconds, include_days=False):
        total_seconds = max(0, float(total_seconds))
        if include_days:
            total_minutes = int(total_seconds // 60)
            days, rem_minutes = divmod(total_minutes, 1440)
            hours, minutes = divmod(rem_minutes, 60)
            if days:
                return f"{days}d {hours}h {minutes}m"
            return f"{hours}h {minutes}m"
        return f"{total_seconds:.3f} s"

    def _read_timers(self, values, errors):
        fn = self._optional_functions.get("cnc_rdtimer")
        if fn is None:
            errors["Power_On_Time"] = "cnc_rdtimer is not exported by this DLL"
            errors["Cycle_Time"] = "cnc_rdtimer is not exported by this DLL"
            return
        for timer_type, key in ((0, "Power_On_Time"), (3, "Cycle_Time")):
            timer = IODBTIME()
            rc = self._read_with_handle_retry(fn, timer_type, ctypes.byref(timer))
            if rc != 0:
                errors[key] = f"cnc_rdtimer type {timer_type} return code: {rc}"
                continue
            minutes = self._decode_timer_field(timer.minute)
            milliseconds = self._decode_timer_field(timer.msec)
            # Keep the timer's native minute + millisecond units; only
            # correct the byte order of the 32-bit fields above.
            total_seconds = minutes * 60.0 + milliseconds / 1000.0
            if key == "Power_On_Time":
                values[key] = self._format_duration(total_seconds, include_days=True)
            else:
                values[key] = self._format_duration(total_seconds)
            errors.pop(key, None)

    def _read_energy_consumption(self, values, errors):
        fn = self._optional_functions.get("cnc_diagnoss")
        if fn is None:
            for key in ("Instantaneous_Power", "Energy_Consumption", "Net_Energy", "Regenerated_Energy"):
                errors[key] = "cnc_diagnoss is not exported by this DLL"
            return

        # Read-only diagnostics verified on the tested Series 0i-MF Plus:
        # 4900 = candidate combined servo/spindle power in W;
        # 4910/4911/4912 = net/consumed/regenerated energy in 0.001 kWh units.
        diagnostic_map = {
            4900: ("Instantaneous_Power", 1.0, "W"),
            4910: ("Net_Energy", 0.001, "kWh"),
            4911: ("Energy_Consumption", 0.001, "kWh"),
            4912: ("Regenerated_Energy", 0.001, "kWh"),
        }
        for diagnostic_number, (key, scale, unit) in diagnostic_map.items():
            result = ODBDGN()
            rc = self._read_with_handle_retry(
                fn, diagnostic_number, 0, ctypes.sizeof(ODBDGN), ctypes.byref(result)
            )
            if rc == 0:
                raw = int(result.ldata)
                if raw >= 0:
                    values[key] = raw * scale
                    errors.pop(key, None)
                else:
                    errors[key] = f"Unexpected negative diagnostic {diagnostic_number} value: {raw}"
            else:
                errors[key] = f"Diagnostic {diagnostic_number} ({unit}) return code: {rc}"

    def _read_feed_override(self, values, errors):
        fn = self._optional_functions.get("cnc_rdopnlsgnl")
        if fn is None:
            errors["Feed_Override_Percent"] = "cnc_rdopnlsgnl is not exported by this DLL"
            return
        signals = IODBSGNL()
        rc = self._read_with_handle_retry(fn, 1 << 5, ctypes.byref(signals))
        if rc == 0:
            code = int(signals.feed_ovrd)
            if 0 <= code <= 20:
                values["Feed_Override_Percent"] = code * 10
                errors.pop("Feed_Override_Percent", None)
            else:
                errors["Feed_Override_Percent"] = f"Unexpected feed override code: {code}"
        else:
            errors["Feed_Override_Percent"] = f"FOCAS return code: {rc}"

    def _read_active_alarms(self, values, errors):
        fn = self._optional_functions.get("cnc_rdalmmsg")
        if fn is None:
            errors["Active_Alarm_Number"] = "cnc_rdalmmsg is not exported by this DLL"
            errors["Active_Alarm_Message"] = "cnc_rdalmmsg is not exported by this DLL"
            return
        capacity = 50
        count = ctypes.c_short(capacity)
        alarms = (ODBALMMSG * capacity)()
        rc = self._read_with_handle_retry(fn, -1, ctypes.byref(count), alarms)
        if rc == 0:
            actual_count = max(0, min(int(count.value), capacity))
            if actual_count:
                first = alarms[0]
                values["Active_Alarm_Number"] = int(first.alm_no)
                msg_len = max(0, min(int(first.msg_len), 32))
                first_msg = bytes(first.alm_msg[:msg_len]).decode("ascii", errors="replace").strip()
                values["Active_Alarm_Message"] = first_msg or f"Alarm type {int(first.type)}"
                all_messages = []
                for item in alarms[:actual_count]:
                    length = max(0, min(int(item.msg_len), 32))
                    text = bytes(item.alm_msg[:length]).decode("ascii", errors="replace").strip()
                    all_messages.append(f"{int(item.alm_no)}: {text}" if text else str(int(item.alm_no)))
                values["Active_Alarm_Message"] = " | ".join(all_messages)
            else:
                values["Active_Alarm_Number"] = 0
                values["Active_Alarm_Message"] = "No active alarms"
            errors.pop("Active_Alarm_Number", None)
            errors.pop("Active_Alarm_Message", None)
        else:
            errors["Active_Alarm_Number"] = f"FOCAS return code: {rc}"
            errors["Active_Alarm_Message"] = f"FOCAS return code: {rc}"

    def _read_parts_count(self, values, errors):
        fn = self._optional_functions.get("cnc_rdmacro")
        if fn is None:
            errors["Parts_Count"] = "cnc_rdmacro is not exported by this DLL"
            return
        macro = ODBM()
        rc = self._read_with_handle_retry(
            fn, 3901, ctypes.sizeof(ODBM), ctypes.byref(macro)
        )
        if rc == 0:
            if macro.dec_val == -1:
                errors["Parts_Count"] = "Macro variable #3901 is unavailable"
            else:
                values["Parts_Count"] = macro.mcr_val * (10 ** (-macro.dec_val))
                errors.pop("Parts_Count", None)
        else:
            errors["Parts_Count"] = f"FOCAS return code: {rc}"

    def _read_tool_number(self, values, errors):
        fn = self._optional_functions.get("cnc_rdmacro")
        if fn is None:
            errors["Tool_Number"] = "cnc_rdmacro is not exported by this DLL"
            return
        macro = ODBM()
        rc = self._read_with_handle_retry(
            fn, 4120, ctypes.sizeof(ODBM), ctypes.byref(macro)
        )
        if rc != 0:
            errors["Tool_Number"] = f"FOCAS macro #4120 read return code: {rc}"
            return
        decimals = int(macro.dec_val)
        raw = int(macro.mcr_val)
        value = raw / (10 ** decimals) if decimals >= 0 else raw * (10 ** abs(decimals))
        values["Tool_Number"] = int(value) if float(value).is_integer() else value
        errors.pop("Tool_Number", None)

    def _read_alarm_status(self, values, errors):
        fn = self._optional_functions.get("cnc_alarm2")
        if fn is None:
            errors["Alarm_Status"] = "cnc_alarm2 is not exported by this DLL"
            return
        bitmask = ctypes.c_int32(0)
        rc = self._read_with_handle_retry(fn, ctypes.byref(bitmask))
        if rc == 0:
            values["Alarm_Status"] = bool(ctypes.c_uint32(bitmask.value).value)
            errors.pop("Alarm_Status", None)
        else:
            errors["Alarm_Status"] = f"cnc_alarm2 return code: {rc}"

    def _read_custom_parameters(self, values, errors, custom_parameters=()):
        """Read user-configured FANUC signals through read-only FOCAS calls."""
        for item in custom_parameters:
            key = item["key"]
            method = item.get("method")
            try:
                if method == "Macro Variable":
                    fn = self._optional_functions.get("cnc_rdmacro")
                    if fn is None:
                        raise RuntimeError("cnc_rdmacro is not exported by this FOCAS DLL")
                    macro_no = int(item.get("address", 0))
                    if not 1 <= macro_no <= 9999:
                        raise ValueError("Macro variable number must be between 1 and 9999")
                    result = ODBM()
                    rc = self._read_with_handle_retry(
                        fn, macro_no, ctypes.sizeof(ODBM), ctypes.byref(result)
                    )
                    if rc != 0:
                        raise RuntimeError(f"FOCAS macro #{macro_no} return code: {rc}")
                    decimals = int(result.dec_val)
                    raw = int(result.mcr_val)
                    value = raw / (10 ** decimals) if decimals >= 0 else raw * (10 ** abs(decimals))
                elif method == "PMC Address":
                    fn = self._optional_functions.get("pmc_rdpmcrng")
                    if fn is None:
                        raise RuntimeError("pmc_rdpmcrng is not exported by this FOCAS DLL")
                    address_type = int(item.get("address_type", -1))
                    address = int(item.get("address", -1))
                    data_type = item.get("data_type", "Byte")
                    pmc_formats = {
                        "Byte": (0, 1, ctypes.c_uint8),
                        "Word": (1, 2, ctypes.c_int16),
                        "Long": (2, 4, ctypes.c_int32),
                        "Float 32-bit": (4, 4, ctypes.c_float),
                    }
                    if address_type not in range(14):
                        raise ValueError("Unsupported PMC address area")
                    if not 0 <= address <= 65535:
                        raise ValueError("PMC address must be between 0 and 65535")
                    if data_type not in pmc_formats:
                        raise ValueError("Unsupported PMC data type")
                    focas_type, width, value_type = pmc_formats[data_type]
                    end_address = address + width - 1
                    if end_address > 65535:
                        raise ValueError("PMC address range exceeds 65535")
                    buffer_length = 8 + width
                    buffer = ctypes.create_string_buffer(buffer_length)
                    rc = self._read_with_handle_retry(
                        fn, address_type, focas_type, address, end_address,
                        buffer_length, ctypes.cast(buffer, ctypes.c_void_p)
                    )
                    if rc != 0:
                        raise RuntimeError(
                            f"FOCAS PMC read area {item.get('area', '?')}{address}, "
                            f"type {data_type}, return code: {rc}"
                        )
                    raw_value = value_type.from_buffer(buffer, 8).value
                    bit = item.get("bit")
                    if bit is not None:
                        if data_type != "Byte" or not 0 <= int(bit) <= 7:
                            raise ValueError("Bit selection is supported only for Byte data (bit 0–7)")
                        value = bool((int(raw_value) >> int(bit)) & 1)
                    else:
                        value = float(raw_value) * float(item.get("scale", 1.0))
                        if data_type != "Float 32-bit" and float(value).is_integer():
                            value = int(value)
                elif method == "Diagnostic":
                    fn = self._optional_functions.get("cnc_diagnoss")
                    if fn is None:
                        raise RuntimeError("cnc_diagnoss is not exported by this FOCAS DLL")
                    diag_no = int(item.get("address", -1))
                    axis = int(item.get("axis", 0))
                    if not 0 <= diag_no <= 32767:
                        raise ValueError("Diagnostic number must be between 0 and 32767")
                    if not 0 <= axis <= 8:
                        raise ValueError("Axis must be 0 (common) or 1–8")
                    result = ODBDGN()
                    rc = self._read_with_handle_retry(
                        fn, diag_no, axis, ctypes.sizeof(ODBDGN), ctypes.byref(result)
                    )
                    if rc != 0:
                        raise RuntimeError(f"FOCAS diagnostic {diag_no}, axis {axis}, return code: {rc}")
                    data_type = item.get("data_type", "Signed 32-bit")
                    readers = {
                        "Bit": lambda: bool(result.ubyte),
                        "Signed 8-bit": lambda: int(result.cdata),
                        "Unsigned 8-bit": lambda: int(result.ubyte),
                        "Signed 16-bit": lambda: int(result.idata),
                        "Signed 32-bit": lambda: int(result.ldata),
                        "Float 32-bit": lambda: float(result.fdata),
                    }
                    if data_type not in readers:
                        raise ValueError("Unsupported diagnostic data type")
                    value = readers[data_type]()
                    # A Bit diagnostic is a logical state (False/True), not a
                    # scaled numeric measurement. Preserve it as a boolean.
                    if data_type != "Bit":
                        value *= float(item.get("scale", 1.0))
                else:
                    raise ValueError("Unsupported FANUC custom read method")

                values[key] = value
                errors.pop(key, None)
            except Exception as exc:
                values[key] = None
                errors[key] = str(exc).splitlines()[0][:180]

    def read_tool_offsets(self, tool_number):
        """Read four M-series tool offset types without modifying the CNC.

        The tested controller returned raw values scaled by 1000 relative to
        the displayed mm values (e.g. 135780 -> 135.780). Keep raw values too.
        """
        fn = self._optional_functions.get("cnc_rdtofs")
        if fn is None:
            raise RuntimeError("The loaded FOCAS DLL does not export cnc_rdtofs.")
        tool_number = int(tool_number)
        if not 1 <= tool_number <= 9999:
            raise ValueError("Tool offset number must be between 1 and 9999.")

        labels = {
            0: "Cutter radius wear",
            1: "Cutter radius geometry",
            2: "Tool length wear",
            3: "Tool length geometry",
        }
        results = {}
        for offset_type, label in labels.items():
            data = self.ODBTOFS()
            rc = self._read_with_handle_retry(
                fn, tool_number, offset_type, ctypes.sizeof(self.ODBTOFS),
                ctypes.byref(data)
            )
            if rc != 0:
                raise RuntimeError(
                    f"{label} read failed for tool {tool_number}; FOCAS return code: {rc}"
                )
            if int(data.datano) != tool_number or int(data.type) != offset_type:
                raise RuntimeError(
                    f"FOCAS returned unexpected offset identity: number={data.datano}, "
                    f"type={data.type}; requested number={tool_number}, type={offset_type}."
                )
            raw = int(data.data)
            results[offset_type] = {
                "label": label,
                "raw": raw,
                "value": raw / 1000.0,
                "unit": "mm",
            }
        return results

    def read_data(self, custom_parameters=()):
        values, errors = {}, {}
        for group in PARAMETERS.values():
            for key, _label in group:
                values[key] = None
                errors[key] = "Not yet mapped to a verified FANUC FOCAS read"

        status = self.ODBST()
        rc = self._read_with_handle_retry(
            self.dll.cnc_statinfo, ctypes.byref(status)
        )
        self._check(rc, "Reading FANUC CNC status")

        feed = self.ODBACT()
        rc = self._read_with_handle_retry(self.dll.cnc_actf, ctypes.byref(feed))
        if rc == 0:
            values["Feed_Rate"] = feed.data
            errors.pop("Feed_Rate", None)
        else:
            errors["Feed_Rate"] = f"FOCAS return code: {rc}"

        spindle = self.ODBACT()
        rc = self._read_with_handle_retry(self.dll.cnc_acts, ctypes.byref(spindle))
        if rc == 0:
            values["Spindle_RPM"] = spindle.data
            errors.pop("Spindle_RPM", None)
        else:
            errors["Spindle_RPM"] = f"FOCAS return code: {rc}"

        mode_names = {
            0: "MDI", 1: "AUTO / MEMORY", 3: "EDIT", 4: "HANDLE",
            5: "JOG", 6: "TEACH IN JOG", 7: "TEACH IN HANDLE",
            8: "INCREMENTAL FEED", 9: "REFERENCE", 10: "REMOTE",
        }
        run_names = {
            0: "RESET / NOT READY", 1: "STOP", 2: "HOLD",
            3: "CYCLE START", 4: "MANUAL / JOG MDI",
        }
        values["Machine_Mode"] = mode_names.get(status.aut, f"Unknown ({status.aut})")
        values["Operation_Status"] = run_names.get(status.run, f"Unknown ({status.run})")
        values["Alarm_Status"] = bool(status.alarm)
        values["Emergency_Status"] = bool(status.emergency)
        for key in ("Machine_Mode", "Operation_Status", "Alarm_Status", "Emergency_Status"):
            errors.pop(key, None)

        self._read_axis_speed(values, errors)
        self._read_axis_load(values, errors)
        self._read_axis_temperatures(values, errors)
        self._read_spindle_load(values, errors)
        self._read_main_program(values, errors)
        self._read_program_numbers(values, errors)
        self._read_timers(values, errors)
        self._read_energy_consumption(values, errors)
        self._read_feed_override(values, errors)
        self._read_active_alarms(values, errors)
        self._read_alarm_status(values, errors)
        self._read_parts_count(values, errors)
        self._read_tool_number(values, errors)

        errors["Alarm_History"] = "Historical alarm log has not been mapped"
        errors["Warning_Status"] = "Warning signal is not yet verified; cnc_alarm2 reports alarm categories, not a confirmed warning bit"
        errors["Spindle_Override"] = "Standard spindle override field is not used on this 0i controller; a verified PMC/machine-builder signal is required"
        errors["Spindle_Motor_Temperature"] = "No verified spindle-motor temperature diagnostic is available yet"
        errors["Spindle_Motor_Power"] = "No verified spindle-only power signal is available; diagnostic 4900 is combined axis/spindle power"
        errors["Axis_Motor_Power"] = "No verified per-axis motor power signal is available; diagnostic 4900 is combined axis/spindle power"

        self._read_custom_parameters(values, errors, custom_parameters)

        return values, errors

    def disconnect(self):
        if getattr(self, "connected", False):
            try:
                rc = self.dll.cnc_freelibhndl(int(self.handle.value))
                self._check(rc, "FOCAS disconnect")
            finally:
                self.connected = False
                self.handle = ctypes.c_ushort(0)
                if self._dll_directory_handle is not None:
                    try:
                        self._dll_directory_handle.close()
                    except Exception:
                        pass
                    self._dll_directory_handle = None


def display_value(value, key):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "ACTIVE" if value else "NORMAL"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(x) for x in value)
    if isinstance(value, float):
        return f"{value:,.2f}"
    return str(value)


def metric_label(key):
    labels = {k: label for group in PARAMETERS.values() for k, label in group}
    labels.update({c["key"]: c["name"] for c in st.session_state.get("custom_nodes", [])})
    labels.update({c["key"]: c["name"] for c in st.session_state.get("fanuc_custom_parameters", [])})
    return labels.get(key, key.replace("_", " "))


if "mapping" not in st.session_state:
    st.session_state.mapping = load_mapping()
if "custom_nodes" not in st.session_state:
    st.session_state.custom_nodes = load_custom_nodes()
if "fanuc_custom_parameters" not in st.session_state:
    st.session_state.fanuc_custom_parameters = load_fanuc_custom_parameters()
if "ua_client" not in st.session_state:
    st.session_state.ua_client = None
if "fanuc_client" not in st.session_state:
    st.session_state.fanuc_client = None
if "heidenhain_client" not in st.session_state:
    st.session_state.heidenhain_client = None
if "connected" not in st.session_state:
    st.session_state.connected = False
if "history" not in st.session_state:
    st.session_state.history = []
if "live_refresh_paused" not in st.session_state:
    st.session_state.live_refresh_paused = False
if "latest_values" not in st.session_state:
    st.session_state.latest_values = {}
if "latest_errors" not in st.session_state:
    st.session_state.latest_errors = {}
if "last_successful_sample" not in st.session_state:
    st.session_state.last_successful_sample = None
if "history_archive_path" not in st.session_state:
    st.session_state.history_archive_path = None

# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("## CNC Monitoring")
    manufacturer = st.selectbox("Machine type", list(MACHINE_MODELS.keys()))
    model = st.selectbox("Machine model", MACHINE_MODELS[manufacturer])
    active_parameters = parameters_for_manufacturer(manufacturer)
    active_parameter_count = sum(len(group) for group in active_parameters.values())
    source_mode = st.radio("Data source", [LIVE_MODE, FILE_MODE])
    uploaded = None
    autoplay = False

    if source_mode == FILE_MODE:
        uploaded = st.file_uploader("Upload data file (CSV or Excel)", type=["csv", "xlsx"])
        autoplay = st.checkbox(
            "Auto-play replay", value=False,
            help="Steps through the records one by one at the refresh interval below."
        )
        st.caption(
            "Column names are matched to the dashboard parameters automatically. "
            "Use the slider on the dashboard to move through the records."
        )
        endpoint = uploaded.name if uploaded is not None else "No file uploaded"
    else:
        endpoint_ip = st.text_input("CNC IP address", "192.168.100.0")
        if manufacturer == "Fanuc":
            port = st.number_input("FOCAS TCP port", min_value=1, max_value=65535, value=8193)
            focas_dll = ""  # FOCAS DLL is auto-discovered by FanucFocasClient.
            endpoint = f"{endpoint_ip.strip()}:{int(port)} (FOCAS)"
            st.caption(
                "FANUC uses FOCAS over Ethernet (commonly TCP 8193). "
                "The dashboard automatically searches its project folders, common FANUC folders, "
                "and Windows PATH for the compatible FOCAS DLL. Keep dependent FANUC DLLs together."
            )
        elif manufacturer == "Heidenhain":
            port = st.number_input("LSV-2 TCP port", min_value=1, max_value=65535, value=19000)
            endpoint = f"{endpoint_ip.strip()}:{int(port)} (LSV-2)"
            st.caption(
                "HEIDENHAIN uses the verified LSV-2 file-transfer route here. "
                "The dashboard reads TOOL.T and TOOL_P.TCH; live PLC/DNC signals are not enabled."
            )
        else:
            port = st.number_input("OPC UA port", min_value=1, max_value=65535, value=4840)
            endpoint = f"opc.tcp://{endpoint_ip.strip()}:{int(port)}"
            username = st.text_input("Username (if required)", "")
            password = st.text_input("Password (if required)", type="password")
            st.caption(
                "Default endpoint assumes OPC UA is enabled on the CNC. "
                "Confirm the actual endpoint and security settings with the machine administrator."
            )

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Connect", use_container_width=True, type="primary"):
                disconnect_client()
                try:
                    if manufacturer == "Fanuc":
                        client = FanucFocasClient(endpoint_ip.strip(), int(port), focas_dll)
                        st.session_state.fanuc_client = client
                    elif manufacturer == "Heidenhain":
                        client = HeidenhainLSV2Client(
                            endpoint_ip.strip(), int(port), APP_DIR / "data_history" / "heidenhain_cache"
                        )
                        client.connect()
                        client.refresh_reference_data()
                        st.session_state.heidenhain_client = client
                    else:
                        client = Client(url=endpoint, timeout=5)
                        if username:
                            client.set_user(username)
                            client.set_password(password)
                        client.connect()
                        st.session_state.ua_client = client

                    st.session_state.connected = True
                    st.session_state.endpoint = endpoint
                    st.session_state.active_manufacturer = manufacturer
                    st.success("Connected")
                except Exception as exc:
                    st.session_state.connected = False
                    st.error(f"Connection failed: {str(exc)[:350]}")

        with col_b:
            if st.button("Disconnect", use_container_width=True):
                disconnect_client()
                st.info("Disconnected")

        st.markdown("---")
        st.markdown("### Additional parameters")
        if manufacturer == "Fanuc":
            st.caption(
                "Create read-only FANUC custom signals using a FOCAS diagnostic, CNC macro variable, "
                "or PMC address. Use only addresses confirmed in the CNC/PMC documentation. "
                "PMC access is read-only; the dashboard never writes to PMC memory."
            )
            # Keep the method selector OUTSIDE the form. Streamlit forms do not
            # rerun when a selectbox changes, so conditional PMC/Diagnostic fields
            # would otherwise remain stuck on the previous method until submission.
            fanuc_method = st.selectbox(
                "FOCAS read method",
                ["Diagnostic", "Macro Variable", "PMC Address"],
                key="fanuc_custom_read_method",
            )
            with st.form("add_fanuc_custom_parameter", clear_on_submit=True):
                fanuc_name = st.text_input("Parameter name", placeholder="e.g. Hydraulic Pressure")
                fanuc_address_type = None
                fanuc_area = None
                fanuc_bit = None
                if fanuc_method == "Diagnostic":
                    fanuc_address = st.number_input(
                        "Diagnostic number", min_value=0, max_value=32767, value=0, step=1,
                        help="FOCAS diagnostic number from the controller/machine-builder documentation."
                    )
                elif fanuc_method == "Macro Variable":
                    fanuc_address = st.number_input(
                        "Macro variable number", min_value=1, max_value=9999, value=500, step=1,
                        help="Macro variable number, e.g. 500 for #500."
                    )
                else:
                    pmc_areas = {
                        "G – PMC to CNC": 0, "F – CNC to PMC": 1,
                        "Y – PMC to machine": 2, "X – Machine to PMC": 3,
                        "A – Message display": 4, "R – Internal relay": 5,
                        "T – Timer": 6, "K – Keep relay": 7,
                        "C – Counter": 8, "D – Data table": 9,
                        "M – Input from another PMC path": 10,
                        "N – Output to another PMC path": 11,
                        "E – Extra relay": 12, "Z – System relay": 13,
                    }
                    area_label = st.selectbox("PMC address area", list(pmc_areas))
                    fanuc_area = area_label.split(" ", 1)[0]
                    fanuc_address_type = pmc_areas[area_label]
                    fanuc_address = st.number_input(
                        "PMC address number", min_value=0, max_value=65535, value=0, step=1,
                        help="Enter the numeric address from the PMC ladder/I/O documentation."
                    )
                fanuc_axis = 0
                fanuc_data_type = "Signed 32-bit"
                fanuc_scale = 1.0
                if fanuc_method == "Diagnostic":
                    fanuc_axis = st.selectbox(
                        "Axis selector", [0, 1, 2, 3, 4, 5, 6, 7, 8], index=0,
                        format_func=lambda x: {0: "0 – Common / non-axis", 1: "1 – X", 2: "2 – Y", 3: "3 – Z"}.get(x, f"{x} – Axis {x}")
                    )
                    fanuc_data_type = st.selectbox(
                        "Diagnostic data type",
                        ["Bit", "Signed 8-bit", "Unsigned 8-bit", "Signed 16-bit", "Signed 32-bit", "Float 32-bit"],
                        index=4,
                        help="Select Bit for diagnostics documented as Bit in the FANUC manual. Bit values are displayed as TRUE/FALSE; scaling is not applied."
                    )
                elif fanuc_method == "PMC Address":
                    fanuc_data_type = st.selectbox(
                        "PMC data type", ["Byte", "Word", "Long", "Float 32-bit"],
                        help="Select the data representation used by the PMC ladder. Float32 availability depends on the CNC/PMC series."
                    )
                    if fanuc_data_type == "Byte":
                        bit_choice = st.selectbox(
                            "Bit selection", ["Whole byte"] + list(range(8)),
                            format_func=lambda x: x if isinstance(x, str) else f"Bit {x}"
                        )
                        fanuc_bit = None if bit_choice == "Whole byte" else int(bit_choice)
                if fanuc_method in ("Diagnostic", "PMC Address"):
                    fanuc_scale = st.number_input(
                        "Scaling factor", value=1.0, step=0.1, format="%.6f",
                        help="Applied after reading the raw numeric value. Example: 0.1 converts tenths to units. Bit values are shown as TRUE/FALSE."
                    )
                fanuc_unit = st.text_input("Unit (optional)", placeholder="e.g. °C, bar, %, mm")
                add_fanuc_clicked = st.form_submit_button("Add FANUC parameter", use_container_width=True)

            if add_fanuc_clicked:
                name = fanuc_name.strip()
                slug = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") or str(int(time.time()))
                key = f"FanucCustom_{slug}"
                duplicate_names = {c["name"].lower() for c in st.session_state.fanuc_custom_parameters}
                built_in_names = {label.lower() for group in active_parameters.values() for _key, label in group}
                if not name:
                    st.error("Enter a parameter name.")
                elif name.lower() in duplicate_names or name.lower() in built_in_names or key in {c["key"] for c in st.session_state.fanuc_custom_parameters}:
                    st.error("A parameter with this name already exists.")
                else:
                    item = {
                        "key": key, "name": name, "method": fanuc_method,
                        "address": int(fanuc_address), "unit": fanuc_unit.strip(),
                    }
                    if fanuc_method == "Diagnostic":
                        item.update({"axis": int(fanuc_axis), "data_type": fanuc_data_type, "scale": float(fanuc_scale)})
                    elif fanuc_method == "PMC Address":
                        item.update({
                            "area": fanuc_area, "address_type": int(fanuc_address_type),
                            "data_type": fanuc_data_type, "bit": fanuc_bit,
                            "scale": float(fanuc_scale),
                        })
                    updated = st.session_state.fanuc_custom_parameters + [item]
                    try:
                        save_fanuc_custom_parameters(updated)
                    except Exception as exc:
                        st.warning(f"Added for this session, but could not save it to disk: {exc}")
                    st.session_state.fanuc_custom_parameters = updated
                    st.success(f"Added FANUC parameter: {name}")
                    st.rerun()

            if st.session_state.fanuc_custom_parameters:
                fanuc_remove = st.multiselect(
                    "Remove FANUC parameters",
                    [c["name"] for c in st.session_state.fanuc_custom_parameters],
                    key="fanuc_remove_parameters"
                )
                if st.button("Remove selected FANUC parameters", use_container_width=True, disabled=not fanuc_remove):
                    updated = [c for c in st.session_state.fanuc_custom_parameters if c["name"] not in fanuc_remove]
                    try:
                        save_fanuc_custom_parameters(updated)
                    except Exception as exc:
                        st.warning(f"Removed for this session, but could not save it to disk: {exc}")
                    st.session_state.fanuc_custom_parameters = updated
                    st.rerun()
        elif manufacturer != "Heidenhain":
            st.caption(
                "Enter a parameter name and its NodeId (as shown in UAExpert) "
                "to add it to the dashboard."
            )
            with st.form("add_custom_node", clear_on_submit=True):
                new_name = st.text_input("Parameter name", placeholder="e.g. Coolant Level")
                new_node = st.text_input("NodeId", placeholder="e.g. ns=2;s=YourNodeId")
                new_unit = st.text_input("Unit (optional)", placeholder="e.g. °C, bar, %")
                add_clicked = st.form_submit_button("Add parameter", use_container_width=True)

            if add_clicked:
                name, node_id, unit = new_name.strip(), new_node.strip(), new_unit.strip()
                slug = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") or str(int(time.time()))
                key = f"Custom_{slug}"
                if not name or not node_id:
                    st.error("Enter both a parameter name and a NodeId.")
                elif key in {c["key"] for c in st.session_state.custom_nodes} or name.lower() in {
                    label.lower() for group in PARAMETERS.values() for _k, label in group
                }:
                    st.error("A parameter with this name already exists.")
                else:
                    updated = st.session_state.custom_nodes + [{
                        "key": key, "name": name, "node_id": node_id, "unit": unit
                    }]
                    try:
                        save_custom_nodes(updated)
                    except Exception as exc:
                        st.warning(f"Added for this session, but could not save it to disk: {exc}")
                    st.session_state.custom_nodes = updated
                    st.success(f"Added {name}.")

            if st.session_state.custom_nodes:
                to_remove = st.multiselect(
                    "Remove parameters", [c["name"] for c in st.session_state.custom_nodes]
                )
                if st.button("Remove selected", use_container_width=True, disabled=not to_remove):
                    updated = [c for c in st.session_state.custom_nodes if c["name"] not in to_remove]
                    try:
                        save_custom_nodes(updated)
                    except Exception as exc:
                        st.warning(f"Removed for this session, but could not save it to disk: {exc}")
                    st.session_state.custom_nodes = updated
                    st.rerun()

        if manufacturer == "Fanuc":
            st.markdown("---")
            st.markdown("### FANUC Maintenance Manual")
            st.caption(
                "Reference manual for the FANUC Series 0i-MODEL F Plus controller. "
                "Keep the PDF in the same folder as this dashboard or in a 'manuals' subfolder."
            )
            manual_name = "FANUC Series 0i-MODEL F Plus Maintenance Manual.pdf"
            manual_candidates = [APP_DIR / "manuals" / manual_name, APP_DIR / manual_name]
            fanuc_manual_path = next((candidate for candidate in manual_candidates if candidate.is_file()), None)
            if st.button("Open FANUC Maintenance Manual", use_container_width=True):
                if fanuc_manual_path is None:
                    st.error(
                        f"Manual not found. Place '{manual_name}' beside the dashboard "
                        "or inside its manuals folder."
                    )
                elif os.name == "nt":
                    try:
                        os.startfile(str(fanuc_manual_path))
                        st.success("FANUC Maintenance Manual opened on the dashboard computer.")
                    except Exception as exc:
                        st.error(f"Could not open the manual: {exc}")
                else:
                    st.error("Opening the local PDF is supported when the dashboard runs on Windows.")
            if fanuc_manual_path is not None:
                st.caption(f"Manual found: {fanuc_manual_path.name}")
        else:
            st.markdown("---")
            st.markdown("### UAExpert")
            uaexpert_path = st.text_input(
                "UAExpert executable path",
                value=r"C:\Users\Public\Desktop\UaExpert.lnk",
                help="Change this if UAExpert.exe is installed in a different folder."
            )
            if st.button("Launch UAExpert", use_container_width=True):
                import shutil
                import subprocess

                executable = uaexpert_path.strip().strip('"')
                located = shutil.which("UaExpert.exe") or shutil.which("UaExpert")
                if os.path.isfile(executable):
                    try:
                        os.startfile(executable)
                        st.success("UAExpert launch requested.")
                    except Exception as exc:
                        st.error(f"Could not launch UAExpert: {exc}")
                elif located:
                    try:
                        subprocess.Popen([located], shell=False)
                        st.success("UAExpert launch requested.")
                    except Exception as exc:
                        st.error(f"Could not launch UAExpert: {exc}")
                else:
                    st.error(
                        "UAExpert.exe was not found at the specified path. "
                        "Install UAExpert or browse to its actual UaExpert.exe location."
                    )

            st.caption(
                "This launches the Windows desktop application on the same computer "
                "where Streamlit is running. If the app is hosted on another computer, "
                "it will launch there—not on the browser user's computer."
            )

            # NodeId configuration is relevant to OPC UA manufacturers only.
            # Keep it visible for Siemens when switching back from HEIDENHAIN.
            if manufacturer != "Heidenhain":
                st.markdown("---")
                st.markdown("### NodeId configuration")
                st.caption(
                    "Paste the exact NodeIds found in UAExpert. Keep the NodeId syntax exactly as shown."
                )
                mapping_text = st.text_area(
                    "Parameter → NodeId JSON",
                    value=json.dumps(st.session_state.mapping, indent=2),
                    height=310,
                    label_visibility="collapsed"
                )
                if st.button("Apply NodeIds", use_container_width=True):
                    try:
                        new_mapping = json.loads(mapping_text)
                        if not isinstance(new_mapping, dict):
                            raise ValueError("JSON must be an object/dictionary.")
                        st.session_state.mapping = new_mapping
                        MAPPING_FILE.parent.mkdir(parents=True, exist_ok=True)
                        MAPPING_FILE.write_text(json.dumps(new_mapping, indent=4), encoding="utf-8")
                        st.success("NodeId mapping applied and saved.")
                    except Exception as exc:
                        st.error(f"Invalid JSON: {exc}")

    st.markdown("---")
    st.markdown("### Acquisition settings")
    refresh_seconds = st.selectbox("Refresh interval", [0.5, 1, 2, 5], index=1)
    if source_mode == LIVE_MODE:
        pause_label = "Resume live refresh" if st.session_state.live_refresh_paused else "Pause live refresh"
        if st.button(pause_label, use_container_width=True):
            st.session_state.live_refresh_paused = not st.session_state.live_refresh_paused
            st.rerun()
        st.caption(
            "Live acquisition is paused." if st.session_state.live_refresh_paused
            else "Live acquisition is running."
        )
    st.caption("Polling faster than the CNC/server can respond may increase network and controller load.")

# ---------------- File loading ----------------
file_df, mapped_keys, ignored_cols, has_time = None, [], [], True
if source_mode == FILE_MODE and uploaded is not None:
    try:
        file_bytes = uploaded.getvalue()
        file_df, mapped_keys, ignored_cols, has_time = load_data_file(uploaded.name, file_bytes)
        file_sig = (uploaded.name, len(file_bytes))
        if st.session_state.get("file_sig") != file_sig:
            st.session_state.file_sig = file_sig
            st.session_state.replay_pos = 1
    except Exception as exc:
        st.error(f"Could not read the file: {exc}")

if st.session_state.get("last_mode") != source_mode:
    st.session_state.last_mode = source_mode
    st.session_state.latest_values = {}
    st.session_state.latest_errors = {}

# ---------------- Header ----------------
title_prefix = "" if manufacturer == "Other" else f"{manufacturer} "
header_title, header_logo = st.columns([5, 1.25], vertical_alignment="center")
with header_title:
    st.title(f"{title_prefix}CNC Monitoring Dashboard")
    st.markdown(
        f"<span class='small-muted'>Machine type: {manufacturer}&nbsp;&nbsp; | &nbsp;&nbsp;"
        f"Model: {model}&nbsp;&nbsp; | &nbsp;&nbsp;"
        f"{'Endpoint' if source_mode == LIVE_MODE else 'Source'}: {html.escape(endpoint)}</span>",
        unsafe_allow_html=True
    )
with header_logo:
    logo_path = next(
        (p for p in (APP_DIR / "assets" / "cmti_logo.png", APP_DIR / "cmti_logo.png") if p.exists()),
        None
    )
    if logo_path is not None:
        st.image(str(logo_path), use_container_width=True)
    else:
        st.caption("Logo not found. Place cmti_logo.png in the assets folder next to main.py.")

status_col1, status_col2, status_col3, status_col4 = st.columns(4)
with status_col1:
    if source_mode == LIVE_MODE:
        connection_label = (
            "FOCAS Connection" if manufacturer == "Fanuc"
            else "LSV-2 Connection" if manufacturer == "Heidenhain"
            else "OPC UA Connection"
        )
        st.metric(
            connection_label,
            "CONNECTED" if st.session_state.connected else "DISCONNECTED"
        )
    else:
        st.metric("Data source", "FILE REPLAY")
with status_col2:
    st.metric("Machine Model", model)
with status_col3:
    if source_mode == LIVE_MODE:
        if manufacturer == "Fanuc":
            st.metric("Configured FOCAS parameters", len(st.session_state.fanuc_custom_parameters))
        elif manufacturer == "Heidenhain":
            st.metric("Live telemetry", "Axis positions")
        else:
            st.metric(
                "Configured NodeIds",
                sum(is_configured(v) for v in st.session_state.mapping.values())
                + len(st.session_state.custom_nodes)
            )
    else:
        active_mapped_count = sum(
            1 for group in active_parameters.values() for key, _ in group if key in mapped_keys
        )
        st.metric("Matched columns", f"{active_mapped_count} / {active_parameter_count}")
with status_col4:
    active_custom_count = 0
    if source_mode == LIVE_MODE:
        active_custom_count = (
            len(st.session_state.fanuc_custom_parameters)
            if manufacturer == "Fanuc"
            else len(st.session_state.custom_nodes) if manufacturer != "Heidenhain"
            else 0
        )
    if manufacturer == "Heidenhain" and source_mode == LIVE_MODE:
        st.metric("Verified live signals", "Axis positions")
    else:
        st.metric("Parameters in dashboard", active_parameter_count + active_custom_count)

if source_mode == FILE_MODE:
    if file_df is None:
        st.info("Upload a CSV or Excel file in the sidebar to replay its data on the dashboard.")
        st.stop()

    missing = [
        metric_label(k) for group in active_parameters.values() for k, _ in group if k not in mapped_keys
    ]
    st.caption(
        f"{len(file_df):,} records loaded"
        + ("" if has_time else " (no timestamp column found, records are spaced 1 second apart)")
        + (f". Dashboard parameters not in the file: {', '.join(missing)}." if missing else ".")
        + (f" File columns not used: {', '.join(ignored_cols)}." if ignored_cols else "")
    )

if source_mode == LIVE_MODE and not st.session_state.connected:
    st.warning(
        "Not connected to the CNC. Enter the machine endpoint and select **Connect** "
        "in the sidebar. You can still configure data while disconnected."
    )
    if manufacturer == "Fanuc":
        st.info(
            "FANUC FOCAS is selected. Only parameters with a verified read path for "
            "the tested controller are shown. Unsupported or not-yet-validated signals "
            "remain available in the dashboard when another machine brand is selected."
        )
    elif manufacturer == "Heidenhain":
        st.info(
            "HEIDENHAIN is disconnected. Connect using LSV-2 to read verified live axis positions."
        )
    else:
        st.info(
            "All parameter panels are included below. Values remain blank until a valid "
            "NodeId is configured and the machine is connected."
        )

fragment_interval = (
    refresh_seconds
    if ((source_mode == LIVE_MODE and not st.session_state.live_refresh_paused) or autoplay)
    else None
)


@st.fragment(run_every=fragment_interval)
def live_dashboard():
    if source_mode == FILE_MODE:
        total = len(file_df)
        if autoplay and st.session_state.replay_pos < total:
            st.session_state.replay_pos += 1
        if total > 1:
            st.slider("Replay position (record number)", 1, total, key="replay_pos")
        else:
            st.session_state.replay_pos = 1

        row = file_df.iloc[st.session_state.replay_pos - 1]
        file_vals, file_errs = {}, {}
        for group in active_parameters.values():
            for key, _label in group:
                if key in file_df.columns:
                    file_vals[key] = row[key]
                else:
                    file_vals[key] = None
                    file_errs[key] = "Column not in file"
        st.session_state.latest_values = file_vals
        st.session_state.latest_errors = file_errs
        st.caption(
            f"Record {st.session_state.replay_pos:,} of {total:,}"
            + (
                f"  |  Timestamp (UTC): {row['Timestamp']:%Y-%m-%d %H:%M:%S.%f}"[:-3]
                if has_time else ""
            )
        )

    if source_mode == LIVE_MODE and st.session_state.connected:
        try:
            if manufacturer == "Fanuc" and st.session_state.fanuc_client is not None:
                vals, errs = st.session_state.fanuc_client.read_data(
                    st.session_state.fanuc_custom_parameters
                )
            elif manufacturer == "Heidenhain" and st.session_state.heidenhain_client is not None:
                # Live axis coordinates are read through the verified INSPECT/R_RI route.
                vals = st.session_state.heidenhain_client.read_axis_positions()
                errs = {}
            elif manufacturer not in ("Fanuc", "Heidenhain") and st.session_state.ua_client is not None:
                # Existing Siemens OPC UA acquisition path intentionally preserved.
                vals, errs = read_machine_data(
                    st.session_state.ua_client,
                    st.session_state.mapping,
                    st.session_state.custom_nodes
                )
            else:
                vals, errs = {}, {}

            if vals:
                st.session_state.latest_values = vals
                st.session_state.latest_errors = errs
                row = {"Timestamp": datetime.now().isoformat(timespec="seconds")}
                row.update(vals)
                st.session_state.history.append(row)
                st.session_state.history = st.session_state.history[-1200:]
                st.session_state.last_successful_sample = datetime.now()
                try:
                    st.session_state.history_archive_path = str(
                        persist_sample(row, manufacturer, endpoint)
                    )
                except Exception as archive_exc:
                    st.session_state.history_archive_error = str(archive_exc)
        except Exception as exc:
            protocol_label = "FOCAS" if manufacturer == "Fanuc" else "LSV-2" if manufacturer == "Heidenhain" else "OPC UA"
            if manufacturer == "Heidenhain":
                st.session_state.latest_errors = {"Axis position read": str(exc)}
            st.error(f"{protocol_label} read cycle failed: {exc}")

    vals = st.session_state.latest_values
    errs = st.session_state.latest_errors

    if source_mode == LIVE_MODE and st.session_state.live_refresh_paused:
        st.info("Live refresh is paused. Displayed values are from the last successful sample.")

    # Data freshness is explicit: retained values are never presented as fresh data.
    if source_mode == LIVE_MODE:
        sample_time = st.session_state.get("last_successful_sample")
        if sample_time is not None:
            age = max(0.0, (datetime.now() - sample_time).total_seconds())
            freshness = "LIVE" if age <= max(5.0, refresh_seconds * 3) else "STALE"
            fcol1, fcol2, fcol3 = st.columns(3)
            fcol1.metric("Data freshness", freshness)
            fcol2.metric("Last successful sample", sample_time.strftime("%H:%M:%S"))
            fcol3.metric("Sample age", f"{age:.1f} s")
            if freshness == "STALE":
                st.warning("Data is stale: showing the last successful sample. Check the CNC connection and read errors.")
        else:
            st.caption("Waiting for the first successful live sample.")

    if manufacturer == "Heidenhain" and source_mode == LIVE_MODE:
        st.markdown("### HEIDENHAIN live machine monitoring")
        hclient = st.session_state.get("heidenhain_client")
        if hclient is None or not hclient.connected:
            st.info("Connect to the HEIDENHAIN controller to start live axis monitoring.")
            return

        st.caption(
            "Live values are read from the controller through read-only LSV-2 INSPECT access. "
            "Only signals verified on this controller are displayed."
        )
        st.markdown("#### Live axis positions")
        axis_labels = [
            ("X_Position", "X axis", "mm"),
            ("Y_Position", "Y axis", "mm"),
            ("Z_Position", "Z axis", "mm"),
            ("C_Position", "C axis", "°"),
            ("B_Position", "B axis", "°"),
        ]
        available_axes = [(key, label, unit) for key, label, unit in axis_labels if key in vals]
        if available_axes:
            cols = st.columns(len(available_axes))
            for col, (key, label, unit) in zip(cols, available_axes):
                with col:
                    try:
                        shown_value = f"{float(vals[key]):,.4f} {unit}"
                    except (TypeError, ValueError):
                        shown_value = str(vals[key])
                    col.metric(label, shown_value)
        else:
            st.warning("Connected, but no successful axis-position sample is available yet.")

        axis_history = [
            row for row in st.session_state.history
            if any(row.get(key) is not None for key, _, _ in axis_labels)
        ]
        if len(axis_history) >= 2:
            hist_df = pd.DataFrame(axis_history)
            hist_df["Sample"] = range(1, len(hist_df) + 1)
            for key, label, unit in axis_labels:
                if key in hist_df.columns and hist_df[key].notna().sum() >= 2:
                    chart_df = hist_df[["Sample", key]].dropna().rename(columns={key: f"{label} ({unit})"})
                    st.markdown(f"#### {label} position trend")
                    st.line_chart(chart_df.set_index("Sample"))

        if st.session_state.latest_errors:
            with st.expander("Live read diagnostics", expanded=True):
                for key, message in st.session_state.latest_errors.items():
                    st.error(f"{key}: {message}")

        st.caption(
            "Verified live telemetry currently available: axis positions only. "
            "Spindle, feed, operating state, active tool, alarms and production signals "
            "will appear only after their live read paths are tested successfully."
        )
        return

    if manufacturer == "Fanuc" and source_mode == LIVE_MODE:
        st.markdown("### FANUC tool offset monitoring")
        fclient = st.session_state.get("fanuc_client")
        if fclient is None or not fclient.connected:
            st.info("Connect to the FANUC controller to read tool offsets.")
        else:
            st.caption(
                "Read-only FOCAS cnc_rdtofs() access. Select an offset number to read "
                "cutter radius wear/geometry and tool length wear/geometry. No CNC values are written."
            )
            tool_col, read_col = st.columns([1, 1])
            with tool_col:
                selected_tool = st.number_input(
                    "Tool offset number", min_value=1, max_value=9999, value=17,
                    step=1, key="fanuc_rdtofs_tool_number"
                )
            with read_col:
                st.write("")
                st.write("")
                read_offsets_clicked = st.button(
                    "Read tool offsets", key="fanuc_read_tool_offsets", use_container_width=True
                )
            if read_offsets_clicked:
                try:
                    st.session_state.fanuc_tool_offset_result = {
                        "tool_number": int(selected_tool),
                        "read_at": datetime.now().strftime("%H:%M:%S"),
                        "offsets": fclient.read_tool_offsets(int(selected_tool)),
                        "error": None,
                    }
                except Exception as exc:
                    st.session_state.fanuc_tool_offset_result = {
                        "tool_number": int(selected_tool),
                        "read_at": datetime.now().strftime("%H:%M:%S"),
                        "offsets": None,
                        "error": str(exc),
                    }
            offset_result = st.session_state.get("fanuc_tool_offset_result")
            if offset_result:
                if offset_result.get("error"):
                    st.error(f"Tool offset read failed: {offset_result['error']}")
                else:
                    st.caption(
                        f"Tool {offset_result['tool_number']} · Last read {offset_result['read_at']} · "
                        "Values shown in mm; raw FOCAS values are available in the details below."
                    )
                    offset_items = [
                        (0, "Cutter radius wear"),
                        (1, "Cutter radius geometry"),
                        (2, "Tool length wear"),
                        (3, "Tool length geometry"),
                    ]
                    offset_cols = st.columns(4)
                    for col, (offset_type, label) in zip(offset_cols, offset_items):
                        item = offset_result["offsets"][offset_type]
                        col.metric(label, f"{item['value']:.3f} {item['unit']}")
                    with st.expander("FOCAS raw offset readings"):
                        raw_rows = [
                            {
                                "Type": offset_type,
                                "Offset": offset_result["offsets"][offset_type]["label"],
                                "Raw value": offset_result["offsets"][offset_type]["raw"],
                                "Displayed value (mm)": f"{offset_result['offsets'][offset_type]['value']:.3f}",
                            }
                            for offset_type, _label in offset_items
                        ]
                        st.dataframe(pd.DataFrame(raw_rows), use_container_width=True, hide_index=True)

    st.markdown("### Live machine status")
    status_keys = [
        "Machine_Mode", "Operation_Status", "Alarm_Status",
        "Emergency_Status", "Active_Alarm_Number"
    ]
    if manufacturer != "Fanuc":
        status_keys.insert(4, "Warning_Status")
    status_cols = st.columns(6)
    for col, key in zip(status_cols, status_keys):
        with col:
            st.metric(metric_label(key), display_value(vals.get(key), key))

    for section, items in active_parameters.items():
        if not items:
            continue
        st.markdown(f"<div class='section-title'>{section}</div>", unsafe_allow_html=True)
        cols = st.columns(4)
        card_items = [item for item in items if item[0] != "Alarm_History"]
        for idx, (key, label) in enumerate(card_items):
            with cols[idx % 4]:
                value = vals.get(key)
                shown = display_value(value, key)
                if key == "Axis_Speed" and value is not None and manufacturer == "Fanuc":
                    try:
                        shown = f"{float(value):,.4f}"
                    except (TypeError, ValueError):
                        pass
                if key == "Axis_Speed" and value is not None and manufacturer == "Fanuc":
                    speed_unit = getattr(st.session_state.fanuc_client, "axis_speed_unit", None)
                    if speed_unit:
                        shown = f"{shown} {speed_unit}"
                st.metric(label, shown)
                if key == "Axis_Speed" and manufacturer == "Fanuc":
                    axis_map = getattr(st.session_state.fanuc_client, "axis_speed_by_axis", {})
                    axis_unit = getattr(st.session_state.fanuc_client, "axis_speed_unit", "mm/min")
                    axis_text = "  |  ".join(
                        f"{axis}: {float(axis_map.get(axis, 0.0)):.2f}"
                        for axis in ("X", "Y", "Z")
                    )
                    st.caption(f"Live axis speeds ({axis_unit}): {axis_text}")
                msg = errs.get(key)
                if msg in ("NodeId not configured", "Column not in file"):
                    st.caption(msg)
                elif msg:
                    st.caption(f"Read issue: {msg}")

    if source_mode == LIVE_MODE:
        st.markdown("<div class='section-title'>Additional parameters</div>", unsafe_allow_html=True)
        custom_nodes = (
            st.session_state.fanuc_custom_parameters if manufacturer == "Fanuc"
            else st.session_state.custom_nodes if manufacturer != "Heidenhain" else []
        )
        if not custom_nodes:
            st.info(
                "No additional parameters yet. Configure them under "
                "'Additional parameters' in the sidebar."
            )
        else:
            cols = st.columns(4)
            for idx, custom in enumerate(custom_nodes):
                with cols[idx % 4]:
                    value = vals.get(custom["key"])
                    shown = display_value(value, custom["key"])
                    if value is not None and custom.get("unit"):
                        shown = f"{shown} {custom['unit']}"
                    st.metric(custom["name"], shown)
                    if errs.get(custom["key"]):
                        st.caption(f"Read issue: {errs[custom['key']]}")

    if manufacturer not in ("Fanuc", "Heidenhain"):
        st.markdown("### Alarm history")
        alarm_history = vals.get("Alarm_History")
        if alarm_history is None:
            st.info("Alarm history is unavailable until its historical source is configured and readable.")
        elif isinstance(alarm_history, (list, tuple)):
            for alarm in alarm_history:
                st.write(f"• {alarm}")
        else:
            st.code(str(alarm_history))

    if source_mode == FILE_MODE and "Active_Alarm_Number" in file_df.columns:
        seen = file_df.iloc[:st.session_state.replay_pos]
        events = seen[
            pd.to_numeric(seen["Active_Alarm_Number"], errors="coerce").fillna(0) != 0
        ]
        if not events.empty:
            st.markdown("**Alarm events up to this record**")
            event_cols = ["Timestamp"] + [
                key for key in (
                    "Active_Alarm_Number", "Alarm_Status",
                    "Warning_Status", "Alarm_History"
                ) if key in events.columns and (manufacturer != "Fanuc" or key not in FANUC_HIDDEN_PARAMETERS)
            ]
            st.dataframe(
                events[event_cols].rename(columns=metric_label),
                use_container_width=True,
                hide_index=True
            )

    st.markdown("### Live trends" if source_mode == LIVE_MODE else "### Trends up to this record")
    if source_mode == FILE_MODE:
        history_df = file_df.iloc[:st.session_state.replay_pos]
    else:
        history_df = pd.DataFrame(st.session_state.history)

    if not history_df.empty:
        df = history_df.copy()
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce", utc=True)
        custom_trend_parameters = (
            st.session_state.fanuc_custom_parameters if manufacturer == "Fanuc"
            else st.session_state.custom_nodes if manufacturer != "Heidenhain" else []
        )
        trend_keys = CHART_KEYS + [c["key"] for c in custom_trend_parameters]
        if manufacturer == "Fanuc":
            trend_keys = [key for key in trend_keys if key not in FANUC_HIDDEN_PARAMETERS]
        st.markdown("#### Graph time range")
        valid_times = df["Timestamp"].dropna()
        if not valid_times.empty:
            min_time = valid_times.min().time().replace(second=0, microsecond=0, tzinfo=None)
            max_time = valid_times.max().time().replace(second=0, microsecond=0, tzinfo=None)
            time_cols = st.columns(2)
            with time_cols[0]:
                time_from = st.time_input(
                    "From", value=min_time, key=f"trend_time_from_{manufacturer}"
                )
            with time_cols[1]:
                time_to = st.time_input(
                    "To", value=max_time, key=f"trend_time_to_{manufacturer}"
                )
            timestamp_times = df["Timestamp"].dt.time
            if time_from <= time_to:
                time_mask = (timestamp_times >= time_from) & (timestamp_times <= time_to)
            else:
                # Supports a range that crosses midnight, e.g. 22:00 to 02:00.
                time_mask = (timestamp_times >= time_from) | (timestamp_times <= time_to)
            df = df[time_mask]
            st.caption("The selected time window is applied to every day in the loaded history.")
        else:
            st.info("No valid timestamps are available for time filtering yet.")
        available = [
            key for key in trend_keys
            if key in df.columns and pd.to_numeric(df[key], errors="coerce").notna().any()
        ]

        if available:
            st.session_state["trend_selection"] = [
                key for key in st.session_state.get("trend_selection", available[:3])
                if key in available
            ]
            selected = st.multiselect(
                "Select parameters to plot",
                available,
                format_func=metric_label,
                key="trend_selection"
            )
            for key in selected:
                chart_df = df[["Timestamp", key]].copy()
                chart_df[key] = pd.to_numeric(chart_df[key], errors="coerce")
                chart_df = chart_df.dropna()
                if not chart_df.empty:
                    fig = px.line(chart_df, x="Timestamp", y=key, title=metric_label(key))
                    fig.update_layout(
                        template="plotly_dark",
                        height=260,
                        margin=dict(l=20, r=20, t=45, b=20),
                        paper_bgcolor="#0b1220",
                        plot_bgcolor="#111827"
                    )
                    fig.update_xaxes(rangeslider_visible=True)
                    st.plotly_chart(fig, use_container_width=True)
                    graph_html = fig.to_html(full_html=True, include_plotlyjs=True).encode("utf-8")
                    safe_key = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(key)).strip("_").lower()
                    st.download_button(
                        f"Download {metric_label(key)} graph (HTML)",
                        data=graph_html,
                        file_name=f"{manufacturer.lower()}_{safe_key}_trend.html",
                        mime="text/html",
                        key=f"download_graph_{manufacturer}_{safe_key}"
                    )
                    numeric = chart_df[key]
                    stat_cols = st.columns(3)
                    stat_cols[0].metric(f"{metric_label(key)} · Min", f"{numeric.min():,.2f}")
                    stat_cols[1].metric("Average", f"{numeric.mean():,.2f}")
                    stat_cols[2].metric("Maximum", f"{numeric.max():,.2f}")
        else:
            st.info("Trend charts will appear when numeric values are available.")

        csv_data = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download captured data as CSV",
            data=csv_data,
            file_name=(
                f"{manufacturer.lower().replace(' ', '_')}_cnc_"
                f"{datetime.now():%Y%m%d_%H%M%S}.csv"
            ),
            mime="text/csv"
        )
        archive_path = st.session_state.get("history_archive_path")
        if source_mode == LIVE_MODE and archive_path and Path(archive_path).exists():
            try:
                archive_bytes = Path(archive_path).read_bytes()
                st.download_button(
                    "Download full local history archive",
                    data=archive_bytes,
                    file_name=Path(archive_path).name,
                    mime="text/csv",
                    help="Includes samples saved across dashboard reruns and app restarts."
                )
            except OSError as archive_exc:
                st.caption(f"History archive could not be read: {archive_exc}")
        if st.session_state.get("history_archive_error"):
            st.warning(f"Local history archive issue: {st.session_state.history_archive_error}")
    else:
        st.info("Trend history will start accumulating after the first successful read.")


live_dashboard()
st.markdown("---")
st.caption(
    "Engineering note: NodeIds, units, scaling, data types and availability depend on the CNC "
    "model, software version, OPC UA server configuration and enabled licenses/options. "
    "Verify each signal against the machine documentation before using it for production or "
    "safety decisions. FANUC additions currently include verified macro #4120 tool number, "
    "servo loads, diagnostics 308/309 temperatures and active alarm reads. Motor power, "
    "energy, spindle override, warning status and historical alarms remain unverified or "
    "unavailable. This dashboard is monitoring-only; it does not write commands to the CNC."
)
