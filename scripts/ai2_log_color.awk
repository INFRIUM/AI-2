# Colour AI2 realtime server log lines for the terminal.
#   green  = 2xx responses, BE delivery done
#   red    = 4xx/5xx responses, rejected requests, BE refusal, AI1 ERROR state
#   yellow = BE delivery retry (temporary)
#   grade  = NORMAL green, CAUTION yellow, WARNING orange, DANGER red, HELD gray (FE colours)
BEGIN {
  G = "\033[32m"; R = "\033[31m"; Y = "\033[33m"; O = "\033[38;5;208m"; GR = "\033[90m"; B = "\033[1m"; N = "\033[0m"
}
{
  line = $0
  if (line ~ /HTTP\/1\.[01]" [45][0-9][0-9]/)                 { line = R line N }
  else if (line ~ /HTTP\/1\.[01]" 2[0-9][0-9]/)               { line = G line N }
  else if (line ~ /요청 거절|다시 보내지 않음|^ERROR/)          { line = R line N }
  else if (line ~ /다시 보냄/)                                  { line = Y line N }
  else if (line ~ /전송 완료/)                                  { line = G line N }
  else if (line ~ /→ BE AI_STATUS/)                             { line = (line ~ /\(200\)/) ? G line N : R line N }
  else if (line ~ /AI1_STATUS .* ERROR /)                       { line = R line N }
  else if (line ~ /B2_RESULT/) {
    sub(/→ NORMAL/,  "→ " B G "NORMAL" N, line)
    sub(/→ CAUTION/, "→ " B Y "CAUTION" N, line)
    sub(/→ WARNING/, "→ " B O "WARNING" N, line)
    sub(/→ DANGER/,  "→ " B R "DANGER" N, line)
    sub(/→ HELD/,    "→ " B GR "HELD" N, line)
  }
  print line
  fflush()
}
