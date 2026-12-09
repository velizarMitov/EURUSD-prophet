//+------------------------------------------------------------------+
//|                                             ProphetFXNYRange.mq5 |
//| Read-only display of expected NY session range (EURUSD / GBPUSD) |
//| Size only -- never predicts direction and never places an order. |
//+------------------------------------------------------------------+
#property copyright "EURUSD-prophet"
#property version   "1.00"
#property indicator_chart_window
#property indicator_plots 0

input string InpFilePath = "EURUSDProphet\\fx_ny_range.tsv";
input int    InpMaxDays  = 10;
input color  InpBandClr  = clrDodgerBlue;
input color  InpRealClr  = clrDimGray;

const string PREFIX = "PFXNY_";

void ClearObjects() {
   int total = ObjectsTotal(0, 0, -1);
   for (int i = total - 1; i >= 0; i--) {
      string name = ObjectName(0, i, 0, -1);
      if (StringFind(name, PREFIX) == 0) ObjectDelete(0, name);
   }
}

void DrawBox(string tag, datetime t1, double p1, datetime t2, double p2, color clr, bool fill, string tip) {
   string name = PREFIX + tag;
   ObjectCreate(0, name, OBJ_RECTANGLE, 0, t1, p1, t2, p2);
   ObjectSetInteger(0, name, OBJPROP_COLOR, clr);
   ObjectSetInteger(0, name, OBJPROP_STYLE, STYLE_DOT);
   ObjectSetInteger(0, name, OBJPROP_WIDTH, 1);
   ObjectSetInteger(0, name, OBJPROP_FILL, fill);
   ObjectSetInteger(0, name, OBJPROP_BACK, true);
   ObjectSetInteger(0, name, OBJPROP_SELECTABLE, false);
   ObjectSetString(0, name, OBJPROP_TOOLTIP, tip);
}

void ReloadFile() {
   ClearObjects();
   if (PeriodSeconds() > PeriodSeconds(PERIOD_H1)) return;
   string sym = Symbol();
   int fh = FileOpen(InpFilePath, FILE_READ | FILE_TXT | FILE_COMMON | FILE_ANSI);
   if (fh == INVALID_HANDLE) return;

   string rows[];
   int count = 0;
   while (!FileIsEnding(fh)) {
      string line = FileReadString(fh);
      if (StringLen(line) == 0 || StringGetCharacter(line, 0) == '#') continue;
      if (StringFind(line, "date\t") == 0) continue;
      string cols[];
      if (StringSplit(line, '\t', cols) < 10) continue;
      if (StringFind(sym, cols[1]) != 0) continue;
      ArrayResize(rows, count + 1);
      rows[count++] = line;
   }
   FileClose(fh);

   int start = MathMax(0, count - InpMaxDays);
   double pip = (SymbolInfoInteger(sym, SYMBOL_DIGITS) == 5 || SymbolInfoInteger(sym, SYMBOL_DIGITS) == 3)
                ? SymbolInfoDouble(sym, SYMBOL_POINT) * 10.0
                : SymbolInfoDouble(sym, SYMBOL_POINT);

   for (int i = start; i < count; i++) {
      string cols[];
      StringSplit(rows[i], '\t', cols);
      datetime day0 = StringToTime(cols[0] + " 15:00");
      datetime day1 = StringToTime(cols[0] + " 22:00");
      double c14 = StringToDouble(cols[3]);
      double half = StringToDouble(cols[4]) * pip * 0.5;
      if (c14 > 0 && half > 0) {
         DrawBox("E_" + IntegerToString(i), day0, c14 + half, day1, c14 - half, InpBandClr, false, cols[8]);
      }
      if (StringLen(cols[6]) > 0 && StringLen(cols[7]) > 0) {
         double rh = StringToDouble(cols[6]);
         double rl = StringToDouble(cols[7]);
         if (rh > rl) {
            DrawBox("R_" + IntegerToString(i), day0, rh, day1, rl, InpRealClr, false, cols[9]);
         }
      }
   }
   ChartRedraw(0);
}

int OnInit() {
   EventSetTimer(300);
   ReloadFile();
   return INIT_SUCCEEDED;
}

void OnDeinit(const int reason) {
   EventKillTimer();
   ClearObjects();
}

void OnTimer() { ReloadFile(); }

int OnCalculate(const int rates_total, const int prev_calculated,
                const datetime &time[], const double &open[], const double &high[],
                const double &low[], const double &close[], const long &tick_volume[],
                const long &volume[], const int &spread[]) {
   return rates_total;
}
//+------------------------------------------------------------------+
