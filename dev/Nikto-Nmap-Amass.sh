#!/usr/bin/env bash
#
# Nikto-Nmap-Amass.sh — Reconocimiento de subdominios (Amass → Nmap → Nikto).
#
# USAR SOLO contra dominios e IP con autorización explícita por escrito.
# Requiere Linux (getent, GNU xargs/timeout) y las herramientas amass, nmap, nikto.
#
set -uo pipefail   # sin -e: queremos continuar si un escaneo individual falla

DOMAIN=""
OUTDIR="recon_$(date +%Y%m%d_%H%M%S)"
NMAP_TIMEOUT=600
NIKTO_TIMEOUT=300
AMASS_TIMEOUT=3600
PARALLEL=1
PASSIVE=0
VULN=0
ASSUME_YES=0
SCOPE_FILE=""

usage() {
  cat <<EOF
Uso: $0 -d DOMINIO [opciones]
  -d, --domain         Dominio objetivo (obligatorio)
  -o, --output         Directorio de salida (default: recon_YYYYMMDD_HHMMSS)
      --scope FILE     Archivo con CIDR/IP autorizados (uno por línea, # comentarios).
                       Las IP fuera de alcance se descartan. Requiere python3.
      --passive        Amass en modo pasivo (-passive; verifica tu versión con 'amass enum -h')
      --vuln           Añade el script NSE 'vuln' a Nmap (lento e intrusivo)
  -j, --parallel N     Escaneos simultáneos (default 1)
      --nmap-timeout S   Timeout por IP en Nmap (default 600)
      --nikto-timeout S  Timeout por objetivo web en Nikto (default 300)
      --amass-timeout S  Timeout total de Amass (default 3600)
  -y, --yes            Confirma que TIENES autorización y omite el aviso interactivo
  -h, --help           Ayuda

Flujo: Amass → limpieza → resolución DNS → (filtro de alcance) → confirmación
       → Nmap por IP única → Nikto por cada subdominio y puerto web detectado.
EOF
}

log()  { printf '[*] %s\n' "$*"; }
warn() { printf '[!] %s\n' "$*" >&2; }
die()  { printf '[x] %s\n' "$*" >&2; exit 1; }

need_val() { [[ $# -ge 2 && -n "${2:-}" ]] || die "Falta el valor de $1"; }
is_uint()  { [[ "$1" =~ ^[0-9]+$ ]] && [[ "$1" -gt 0 ]]; }

# ---- Argumentos ----
while [[ $# -gt 0 ]]; do
  case "$1" in
    -d|--domain)      need_val "$@"; DOMAIN="$2"; shift 2 ;;
    -o|--output)      need_val "$@"; OUTDIR="$2"; shift 2 ;;
    --scope)          need_val "$@"; SCOPE_FILE="$2"; shift 2 ;;
    -j|--parallel)    need_val "$@"; PARALLEL="$2"; shift 2 ;;
    --nmap-timeout)   need_val "$@"; NMAP_TIMEOUT="$2"; shift 2 ;;
    --nikto-timeout)  need_val "$@"; NIKTO_TIMEOUT="$2"; shift 2 ;;
    --amass-timeout)  need_val "$@"; AMASS_TIMEOUT="$2"; shift 2 ;;
    --passive)        PASSIVE=1; shift ;;
    --vuln)           VULN=1; shift ;;
    -y|--yes)         ASSUME_YES=1; shift ;;
    -h|--help)        usage; exit 0 ;;
    *) die "Argumento desconocido: $1" ;;
  esac
done

[[ -n "$DOMAIN" ]] || { usage; die "Falta -d/--domain"; }
DOMAIN=$(printf '%s' "$DOMAIN" | tr 'A-Z' 'a-z')
DOMAIN_RE='^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)+$'
[[ "$DOMAIN" =~ $DOMAIN_RE ]] || die "Dominio inválido: $DOMAIN"

for v in NMAP_TIMEOUT NIKTO_TIMEOUT AMASS_TIMEOUT PARALLEL; do
  is_uint "${!v}" || die "$v debe ser un entero positivo (recibido: '${!v}')"
done
[[ -z "$SCOPE_FILE" || -r "$SCOPE_FILE" ]] || die "No se puede leer --scope: $SCOPE_FILE"

REQUIRED=(amass nmap nikto timeout getent awk xargs)
[[ -n "$SCOPE_FILE" ]] && REQUIRED+=(python3)
for cmd in "${REQUIRED[@]}"; do
  command -v "$cmd" >/dev/null 2>&1 || die "Herramienta requerida no encontrada: $cmd"
done

# ---- Directorios y log ----
mkdir -p "$OUTDIR" || die "No se pudo crear $OUTDIR"
LOG_FILE="$OUTDIR/run.log"
NMAP_DIR="$OUTDIR/nmap"; NIKTO_DIR="$OUTDIR/nikto"
STATUS_DIR="$OUTDIR/.status"; LOGS_DIR="$OUTDIR/logs"
mkdir -p "$NMAP_DIR" "$NIKTO_DIR" "$STATUS_DIR" "$LOGS_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

SUBS_RAW="$OUTDIR/amass_raw.txt"
SUBS="$OUTDIR/subdomains.txt"
RESOLVED_ALL="$OUTDIR/resolved_all.tsv"
TARGETS="$OUTDIR/targets.tsv"
SUMMARY="$OUTDIR/summary.tsv"

NMAP_SCRIPTS="http-enum,ssl-enum-ciphers"
(( VULN )) && NMAP_SCRIPTS+=",vuln"

# ---- Utilidades de escaneo (exportadas para xargs -P) ----

# Subdominios ya filtrados a [a-z0-9.-]; esto es una defensa extra para nombres de archivo.
safe_name() { printf '%s' "$1" | tr -c 'A-Za-z0-9.-' '_'; }

# Puertos abiertos de una IP (desde .gnmap): "80,443"
open_ports() {
  awk -F'Ports: ' '/Ports:/ {
        n = split($2, a, ", ")
        for (i = 1; i <= n; i++) {
          split(a[i], f, "/")
          if (f[2] == "open") printf "%s%s", (c++ ? "," : ""), f[1]
        }
      }' "$NMAP_DIR/$1.gnmap" 2>/dev/null
}

# Objetivos web de una IP: líneas "esquema puerto"
web_targets() {
  awk -F'Ports: ' '/Ports:/ {
        n = split($2, a, ", ")
        for (i = 1; i <= n; i++) {
          split(a[i], f, "/")
          if (f[2] == "open" && f[5] ~ /http/) {
            print ((f[5] ~ /ssl|https/) ? "https" : "http"), f[1]
          }
        }
      }' "$NMAP_DIR/$1.gnmap" 2>/dev/null
}

scan_nmap() {   # $1 = IP
  local ip="$1" rc
  log "Nmap  $ip"
  timeout "$((NMAP_TIMEOUT + 30))" nmap -sV -Pn -T4 \
      --host-timeout "${NMAP_TIMEOUT}s" --script="$NMAP_SCRIPTS" \
      -oA "$NMAP_DIR/$ip" "$ip" >/dev/null 2>"$LOGS_DIR/nmap_$ip.err"
  rc=$?
  if (( rc == 0 )); then echo ok > "$STATUS_DIR/nmap_$ip.txt"
  else echo "fail($rc)" > "$STATUS_DIR/nmap_$ip.txt"; warn "Nmap falló/timeout en $ip (rc=$rc)"; fi
}

scan_nikto() {  # $1 = "subdominio ip esquema puerto"
  local sub ip scheme port safe url out rc findings
  read -r sub ip scheme port <<<"$1"
  safe=$(safe_name "$sub")
  url="$scheme://$sub:$port"
  out="$NIKTO_DIR/${safe}_${port}.txt"
  log "Nikto $url"
  timeout "$((NIKTO_TIMEOUT + 30))" nikto -ask no -h "$url" \
      -maxtime "${NIKTO_TIMEOUT}s" -Format txt -output "$out" \
      >/dev/null 2>"$LOGS_DIR/nikto_${safe}_${port}.err"
  rc=$?
  # Conteo aproximado de hallazgos: líneas "+ ..." que no son cabecera/pie.
  findings=$(grep -E '^\+ ' "$out" 2>/dev/null \
      | grep -Eiv 'Target (IP|Hostname|Port)|Start Time|End Time|host\(s\) tested|SSL Info|^\+ Server:|No CGI' \
      | wc -l)
  (( rc == 0 )) || warn "Nikto falló/timeout en $url (rc=$rc)"
  printf '%s\t%s\t%s\t%s\t%s\n' "$sub" "$ip" "$port" "$([[ $rc -eq 0 ]] && echo ok || echo "fail($rc)")" \
      "$findings" > "$STATUS_DIR/nikto_${safe}_${port}.tsv"
}

build_summary() {
  local sub ip ports nst ntot nfind safe
  printf 'subdomain\tip\topen_ports\tnmap\tnikto_targets\tnikto_findings\n' > "$SUMMARY"
  [[ -s "$TARGETS" ]] || return 0
  while IFS=$'\t' read -r sub ip; do
    ports=$(open_ports "$ip")
    nst=$(cat "$STATUS_DIR/nmap_$ip.txt" 2>/dev/null || echo pendiente)
    safe=$(safe_name "$sub")
    read -r ntot nfind < <(cat "$STATUS_DIR/nikto_${safe}_"*.tsv 2>/dev/null \
        | awk -F'\t' '{n++; s += $5} END {print n+0, s+0}')
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$sub" "$ip" "${ports:--}" "$nst" "$ntot" "$nfind" >> "$SUMMARY"
  done < "$TARGETS"
}

cleanup() {
  trap - INT TERM
  warn "Interrumpido. Generando resumen parcial..."
  pkill -TERM -P "$$" 2>/dev/null
  build_summary
  log "Resumen parcial: $SUMMARY"
  sleep 0.3
  exit 130
}
trap cleanup INT TERM

export -f log warn safe_name open_ports web_targets scan_nmap scan_nikto
export NMAP_DIR NIKTO_DIR STATUS_DIR LOGS_DIR NMAP_TIMEOUT NIKTO_TIMEOUT NMAP_SCRIPTS

log "Salida:  $OUTDIR"
log "Dominio: $DOMAIN"
warn "Recuerda: solo escanear objetivos con autorización explícita por escrito."

# ---- 1) Amass ----
log "Enumerando subdominios con Amass..."
AMASS_ARGS=(enum -d "$DOMAIN" -o "$SUBS_RAW")
(( PASSIVE )) && AMASS_ARGS+=(-passive)
timeout "$AMASS_TIMEOUT" amass "${AMASS_ARGS[@]}" >"$OUTDIR/amass.log" 2>&1 \
  || warn "Amass terminó con error/timeout; se usa lo obtenido (ver $OUTDIR/amass.log)."

[[ -s "$SUBS_RAW" ]] || die "Amass no devolvió resultados. Abortando."

# Extrae FQDN del dominio, incluso desde líneas de relaciones de Amass v4
# ("a.ex.com (FQDN) --> a_record --> 1.2.3.4 (IPAddress)").
D_ESC=${DOMAIN//./\\.}
grep -Eiow "([A-Za-z0-9_-]+\.)*${D_ESC}" "$SUBS_RAW" \
  | tr 'A-Z' 'a-z' \
  | grep -E '^[a-z0-9]' | grep -v '_' \
  | awk 'length($0) <= 253' \
  | sort -u > "$SUBS"

N_SUB=$(wc -l < "$SUBS")
[[ "$N_SUB" -gt 0 ]] || die "Lista de subdominios vacía tras limpieza."
log "Subdominios únicos: $N_SUB"

# ---- 2) Resolución DNS ----
log "Resolviendo subdominios..."
: > "$RESOLVED_ALL"
while IFS= read -r s; do
  [[ -z "$s" ]] && continue
  while IFS= read -r ip; do
    [[ -z "$ip" ]] && continue
    case "$ip" in
      127.*|0.*) warn "Descartado $s → $ip (loopback/no enrutable)"; continue ;;
    esac
    printf '%s\t%s\n' "$s" "$ip" >> "$RESOLVED_ALL"
  done < <(getent ahostsv4 "$s" 2>/dev/null | awk '{print $1}' | sort -u)
done < "$SUBS"

[[ -s "$RESOLVED_ALL" ]] || die "Ningún subdominio resolvió a una IP válida."
log "Resueltos: $(cut -f1 "$RESOLVED_ALL" | sort -u | wc -l) subdominios, $(cut -f2 "$RESOLVED_ALL" | sort -u | wc -l) IP únicas"

# ---- 3) Filtro de alcance ----
if [[ -n "$SCOPE_FILE" ]]; then
  log "Aplicando alcance: $SCOPE_FILE"
  python3 - "$SCOPE_FILE" "$RESOLVED_ALL" > "$TARGETS" <<'PY' || die "Error al procesar --scope (¿CIDR inválido?)"
import sys, ipaddress
nets = []
for line in open(sys.argv[1]):
    line = line.split('#')[0].strip()
    if line:
        nets.append(ipaddress.ip_network(line, strict=False))
for line in open(sys.argv[2]):
    sub, ip = line.rstrip('\n').split('\t')
    if any(ipaddress.ip_address(ip) in n for n in nets):
        print(f"{sub}\t{ip}")
    else:
        print(f"[!] Fuera de alcance, descartado: {sub} -> {ip}", file=sys.stderr)
PY
  [[ -s "$TARGETS" ]] || die "Ningún objetivo dentro del alcance."
else
  cp "$RESOLVED_ALL" "$TARGETS"
  warn "Sin --scope: se escanearán TODAS las IP resueltas (pueden ser CDN/terceros)."
fi

# ---- 4) Confirmación ----
echo
log "Objetivos a escanear (subdominio → IP):"
sed 's/^/    /' "$TARGETS"
echo
if (( ASSUME_YES )); then
  log "Autorización confirmada con --yes."
else
  [[ -r /dev/tty ]] || die "Sin terminal interactiva: usa --yes para confirmar la autorización."
  printf '[?] ¿Tienes autorización escrita para escanear TODAS estas IP? [s/N] ' > /dev/tty
  read -r ans < /dev/tty
  [[ "$ans" == [sS] ]] || die "Cancelado por el usuario."
fi

# ---- 5) Nmap (una vez por IP única) ----
cut -f2 "$TARGETS" | sort -u > "$OUTDIR/ips.txt"
log "Nmap sobre $(wc -l < "$OUTDIR/ips.txt") IP únicas (paralelo: $PARALLEL)..."
xargs -a "$OUTDIR/ips.txt" -P "$PARALLEL" -I{} bash -c 'scan_nmap "$1"' _ {}

# ---- 6) Nikto (por subdominio y puerto web detectado) ----
JOBS="$OUTDIR/nikto_jobs.txt"
: > "$JOBS"
while IFS=$'\t' read -r sub ip; do
  while read -r scheme port; do
    [[ -n "${port:-}" ]] && printf '%s %s %s %s\n' "$sub" "$ip" "$scheme" "$port" >> "$JOBS"
  done < <(web_targets "$ip")
done < "$TARGETS"

if [[ -s "$JOBS" ]]; then
  log "Nikto sobre $(wc -l < "$JOBS") objetivos web (paralelo: $PARALLEL)..."
  xargs -a "$JOBS" -d '\n' -P "$PARALLEL" -I{} bash -c 'scan_nikto "$1"' _ {}
else
  warn "Nmap no detectó servicios web; se omite Nikto."
fi

# ---- 7) Resumen ----
build_summary
log "Escaneos completados."
log "Resumen: $SUMMARY"
log "Nmap   : $NMAP_DIR/"
log "Nikto  : $NIKTO_DIR/"
log "Log    : $LOG_FILE"
sleep 0.3   # deja que 'tee' vacíe su búfer antes de salir
