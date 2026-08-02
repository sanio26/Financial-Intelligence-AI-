import { useEffect, useRef, useState } from "react";
import "./App.css";
import jsPDF from "jspdf";
import html2canvas from "html2canvas";
import * as XLSX from "xlsx";
import { saveAs } from "file-saver";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip
} from "recharts";
const API_URL = "https://financial-intelligence-ai.onrender.com";

function App() {
  const [backendStatus, setBackendStatus] = useState("Connecting...");
  const [companyCount, setCompanyCount] = useState(null);

  const [query, setQuery] = useState("");
  const [companies, setCompanies] = useState([]);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState("");
  const [selectedCompany, setSelectedCompany] = useState(null);

  const [riskData, setRiskData] = useState(null);

const [historyData, setHistoryData] = useState(null);

const [historyLoading, setHistoryLoading] = useState(false);

const [historyError, setHistoryError] = useState("");

const [analyzing, setAnalyzing] = useState(false);

const [analysisError, setAnalysisError] = useState("");


  const searchRequestId = useRef(0);
  const dashboardRef = useRef(null);
  const [financialHistory, setFinancialHistory] = useState([]);
  const [yearFilter, setYearFilter] = useState("ALL");

  // =========================================================
  // BACKEND HEALTH CHECK
  // =========================================================

  useEffect(() => {
    const checkBackend = async () => {
      try {
        const response = await fetch(`${API_URL}/health`);

        if (!response.ok) {
          throw new Error("Backend returned an error.");
        }

        const data = await response.json();

        if (data.status === "healthy") {
          setBackendStatus("Connected");
          setCompanyCount(data.companies);
        } else {
          setBackendStatus("Unavailable");
        }
      } catch (error) {
        console.error(error);
        setBackendStatus("Connection failed");
      }
    };

    checkBackend();
  }, []);

  // =========================================================
  // COMPANY SEARCH
  // =========================================================

  useEffect(() => {
    const cleanQuery = query.trim();

    if (cleanQuery.length < 2) {
      setCompanies([]);
      setSearching(false);
      setSearchError("");
      return;
    }

    const requestId = ++searchRequestId.current;

    const timer = setTimeout(async () => {
      try {
        setSearching(true);
        setSearchError("");

        const response = await fetch(
          `${API_URL}/companies/search?q=${encodeURIComponent(
            cleanQuery
          )}&limit=8`
        );

        if (!response.ok) {
          throw new Error("Company search failed.");
        }

        const data = await response.json();

        if (requestId !== searchRequestId.current) {
          return;
        }

        setCompanies(data.companies || []);
      } catch (error) {
        console.error(error);

        if (requestId === searchRequestId.current) {
          setCompanies([]);
          setSearchError(
            "Unable to search companies. Check that the API is running."
          );
        }
      } finally {
        if (requestId === searchRequestId.current) {
          setSearching(false);
        }
      }
    }, 300);

    return () => clearTimeout(timer);
  }, [query]);

  // =========================================================
  // SELECT COMPANY
  // =========================================================

  const selectCompany = (company) => {
  setSelectedCompany(company);
  setQuery(company);

  setCompanies([]);
  setSearchError("");

  setRiskData(null);
  setHistoryData(null);
  setFinancialHistory([]);

  setHistoryError("");
  setAnalysisError("");
};

  // =========================================================
  // CLEAR COMPANY
  // =========================================================

  const clearSearch = () => {
  setQuery("");

  setCompanies([]);

  setSelectedCompany(null);

  setRiskData(null);

  setHistoryData(null);
  setFinancialHistory([]);

  setSearchError("");

  setHistoryError("");

  setAnalysisError("");
};

  // =========================================================
  // ANALYZE COMPANY
  // =========================================================

  const analyzeCompany = async () => {
    if (!selectedCompany) {
      return;
    }

    try {
      setAnalyzing(true);
      setAnalysisError("");
      setRiskData(null);
      setHistoryData(null);
      setFinancialHistory([]);

setHistoryError("");

setHistoryLoading(true);

      const response = await fetch(
        `${API_URL}/companies/${encodeURIComponent(
          selectedCompany
        )}/risk`
      );

      if (!response.ok) {
        let message = "Unable to analyze this company.";

        try {
          const errorData = await response.json();

          if (errorData.detail) {
            message = errorData.detail;
          }
        } catch {
          // Keep default message.
        }

        throw new Error(message);
      }

const data = await response.json();
console.log("Risk API:", data);

setRiskData(data);

/* -----------------------------
   Load Historical Risk
------------------------------ */

try {

    const historyResponse = await fetch(
        `${API_URL}/companies/${encodeURIComponent(
            selectedCompany
        )}/history`
    );

    if (!historyResponse.ok) {
        throw new Error("Unable to load history.");
    }

    const history = await historyResponse.json();
    console.log("History API:", history);

    setHistoryData(history);
    /* -----------------------------
   Load Financial History
------------------------------ */

const financialResponse = await fetch(
    `${API_URL}/companies/${encodeURIComponent(
        selectedCompany
    )}/financials`
);

if (!financialResponse.ok) {
    throw new Error("Unable to load financial history.");
}

const financialData = await financialResponse.json();

console.log("Financial API:", financialData);

setFinancialHistory(financialData.history);

} catch (err) {

    console.error(err);

    setHistoryError("Unable to load historical risk.");

} finally {

    setHistoryLoading(false);

}

      setTimeout(() => {
        dashboardRef.current?.scrollIntoView({
          behavior: "smooth",
          block: "start",
        });
      }, 100);
    } catch (error) {
      console.error(error);

      setAnalysisError(
        error.message ||
          "Unable to load financial risk analysis."
      );
    } finally {
      setAnalyzing(false);
    }
  };
  // =========================================================
// EXPORT PDF
// =========================================================

const exportPDF = async () => {

    const dashboard =
        dashboardRef.current;

    if (!dashboard) return;

    const canvas = await html2canvas(dashboard, {
        scale: 2
    });

    const image = canvas.toDataURL("image/png");

    const pdf = new jsPDF(
        "p",
        "mm",
        "a4"
    );

    const width =
        pdf.internal.pageSize.getWidth();

    const height =
        (canvas.height * width) /
        canvas.width;

    pdf.addImage(
        image,
        "PNG",
        0,
        0,
        width,
        height
    );

    pdf.save(
        `${riskData.company}_Financial_Report.pdf`
    );

};
// =========================================================
// EXPORT EXCEL
// =========================================================

const exportExcel = () => {

    if (!riskData) return;

    const workbook = XLSX.utils.book_new();

    // ======================================
    // Sheet 1 - Company Summary
    // ======================================

    const summary = [
        ["Company", riskData.company],
        ["Sector", riskData.sector],
        ["Financial Year", riskData.year],
        ["Risk Score", riskData.risk_score],
        ["Risk Level", riskData.risk_level],
    ];

    const summarySheet =
        XLSX.utils.aoa_to_sheet(summary);

    XLSX.utils.book_append_sheet(
        workbook,
        summarySheet,
        "Summary"
    );

    // ======================================
    // Sheet 2 - Financial Metrics
    // ======================================

    const metrics = Object.entries(
        riskData.financial_metrics
    ).map(([key, value]) => ({
        Metric: key,
        Value: value
    }));

    const metricSheet =
        XLSX.utils.json_to_sheet(metrics);

    XLSX.utils.book_append_sheet(
        workbook,
        metricSheet,
        "Financial Metrics"
    );

    // ======================================
    // Sheet 3 - Historical Risk
    // ======================================

    if (history.length > 0) {

        const historySheet =
            XLSX.utils.json_to_sheet(history);

        XLSX.utils.book_append_sheet(
            workbook,
            historySheet,
            "Risk History"
        );

    }

    // ======================================
    // Sheet 4 - Financial History
    // ======================================

    if (financials.length > 0) {

        const financialSheet =
            XLSX.utils.json_to_sheet(financials);

        XLSX.utils.book_append_sheet(
            workbook,
            financialSheet,
            "Financial History"
        );

    }

    // ======================================
    // Sheet 5 - AI Summary
    // ======================================

    const summaryAI =
        financialSummary.map(item => ({
            Summary: item
        }));

    XLSX.utils.book_append_sheet(
        workbook,
        XLSX.utils.json_to_sheet(summaryAI),
        "AI Summary"
    );

    // ======================================
    // Sheet 6 - Recommendations
    // ======================================

    const recommendationSheet =
        recommendations.map(item => ({
            Recommendation: item.text,
            Type: item.type
        }));

    XLSX.utils.book_append_sheet(
        workbook,
        XLSX.utils.json_to_sheet(
            recommendationSheet
        ),
        "Recommendations"
    );

    const excelBuffer =
        XLSX.write(workbook, {
            bookType: "xlsx",
            type: "array"
        });

    const blob = new Blob(
        [excelBuffer],
        {
            type:
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        }
    );

    saveAs(
        blob,
        `${riskData.company}_Financial_Report.xlsx`
    );

};

  // =========================================================
  // FORMAT METRIC
  // =========================================================

  const formatMetricName = (name) => {
    const names = {
      return_on_assets: "Return on Assets",
      "ROCE %": "ROCE",
      roce: "ROCE",
      debt_to_equity: "Debt to Equity",
      interest_coverage: "Interest Coverage",
      net_profit_margin: "Net Profit Margin",
      operating_margin: "Operating Margin",
      sales_growth: "Sales Growth",
      profit_growth: "Profit Growth",
      operating_cashflow_to_assets:
        "Operating Cash Flow / Assets",
      debt_growth: "Debt Growth",
    };

    return (
      names[name] ||
      name
        .replaceAll("_", " ")
        .replace(/\b\w/g, (letter) =>
          letter.toUpperCase()
        )
    );
  };

  const formatMetricValue = (name, value) => {
    if (
      value === null ||
      value === undefined ||
      Number.isNaN(Number(value))
    ) {
      return "N/A";
    }

    const number = Number(value);

    const percentageMetrics = [
      "return_on_assets",
      "net_profit_margin",
      "operating_margin",
      "sales_growth",
      "profit_growth",
      "operating_cashflow_to_assets",
      "debt_growth",
    ];

    if (percentageMetrics.includes(name)) {
      return `${(number * 100).toFixed(1)}%`;
    }

    if (name === "ROCE %" || name === "roce") {
      return `${number.toFixed(1)}%`;
    }

    if (name === "interest_coverage") {
      return `${number.toFixed(2)}x`;
    }

    if (name === "debt_to_equity") {
      return number.toFixed(2);
    }

    return number.toFixed(2);
  };

  // =========================================================
  // RISK LEVEL
  // =========================================================

  const getRiskClass = (riskLevel) => {
    if (!riskLevel) return "";

    return riskLevel
      .toLowerCase()
      .replaceAll(" ", "-");
  };

  const getRiskMessage = (riskLevel) => {
    switch (riskLevel) {
      case "LOW":
        return "Financial indicators currently suggest relatively low predicted distress risk.";

      case "MEDIUM":
        return "Some financial indicators require attention and continued monitoring.";

      case "HIGH":
        return "The model has identified significant financial distress signals.";

      case "VERY HIGH":
        return "The company shows strong financial distress signals based on the model.";

      default:
        return "Machine-learning financial risk assessment.";
    }
  };
  const history = historyData?.history || [];
  const financials = financialHistory || [];
  

const averageRisk =
  history.length > 0
    ? (
        history.reduce((sum, item) => sum + Number(item.risk_score), 0) /
        history.length
      ).toFixed(2)
    : "N/A";
  

const highestRisk =
  history.length > 0
    ? history.reduce((a, b) =>
        Number(a.risk_score) > Number(b.risk_score) ? a : b
      )
    : null;

const lowestRisk =
  history.length > 0
    ? history.reduce((a, b) =>
        Number(a.risk_score) < Number(b.risk_score) ? a : b
      )
    : null;

const latestRisk =
  history.length > 0 ? history[history.length - 1] : null;
// =========================================================
// FINANCIAL GROWTH CALCULATIONS
// =========================================================

const latestFinancial =
  financials.length > 0
    ? financials[financials.length - 1]
    : null;

const previousFinancial =
  financials.length > 1
    ? financials[financials.length - 2]
    : null;

const calculateGrowth = (latest, previous) => {
  if (
    latest === undefined ||
    previous === undefined ||
    previous === null ||
    previous === 0
  ) {
    return 0;
  }

  return (((latest - previous) / previous) * 100).toFixed(1);
};

const revenueGrowth = calculateGrowth(
  latestFinancial?.sales,
  previousFinancial?.sales
);

const profitGrowth = calculateGrowth(
  latestFinancial?.net_profit,
  previousFinancial?.net_profit
);

const cashFlowGrowth = calculateGrowth(
  latestFinancial?.operating_cash_flow,
  previousFinancial?.operating_cash_flow
);

const debtGrowth = calculateGrowth(
  latestFinancial?.total_debt,
  previousFinancial?.total_debt
);
// =========================================================
// AI FINANCIAL SUMMARY
// =========================================================

const financialSummary = [];

if (Number(revenueGrowth) > 0) {
  financialSummary.push(
    `Revenue increased by ${revenueGrowth}% compared to last year.`
  );
} else {
  financialSummary.push(
    `Revenue declined by ${Math.abs(Number(revenueGrowth))}% compared to last year.`
  );
}

if (Number(profitGrowth) > 0) {
  financialSummary.push(
    `Net profit improved by ${profitGrowth}%, indicating stronger profitability.`
  );
} else {
  financialSummary.push(
    `Net profit decreased by ${Math.abs(Number(profitGrowth))}%.`
  );
}

if (Number(cashFlowGrowth) > 0) {
  financialSummary.push(
    `Operating cash flow is improving, which strengthens liquidity.`
  );
} else {
  financialSummary.push(
    `Operating cash flow has weakened compared to last year.`
  );
}

if (Number(debtGrowth) > 0) {
  financialSummary.push(
    `Total debt increased by ${debtGrowth}%, which may require attention.`
  );
} else {
  financialSummary.push(
    `Total debt decreased, improving the company's financial position.`
  );
}
// =========================================================
// FINANCIAL RATIOS
// =========================================================

const latest = latestFinancial || {};

const netProfitMargin =
    latest.sales && latest.net_profit
        ? ((latest.net_profit / latest.sales) * 100).toFixed(2)
        : "0.00";

const debtRatio =
    latest.total_assets && latest.total_debt
        ? ((latest.total_debt / latest.total_assets) * 100).toFixed(2)
        : "0.00";

const cashFlowMargin =
    latest.sales && latest.operating_cash_flow
        ? (
              (latest.operating_cash_flow / latest.sales) *
              100
          ).toFixed(2)
        : "0.00";
// =========================================================
// AI RECOMMENDATIONS
// =========================================================

const recommendations = [];

if (Number(revenueGrowth) > 10) {
    recommendations.push({
        type: "success",
        text: "Revenue growth is strong. Continue investing in business expansion."
    });
} else if (Number(revenueGrowth) < 0) {
    recommendations.push({
        type: "warning",
        text: "Revenue has declined. Review sales strategy and market performance."
    });
}

if (Number(profitGrowth) < 0) {
    recommendations.push({
        type: "warning",
        text: "Profitability is decreasing. Review operating expenses and margins."
    });
} else {
    recommendations.push({
        type: "success",
        text: "Profitability trend remains healthy."
    });
}

if (Number(debtGrowth) > 10) {
    recommendations.push({
        type: "danger",
        text: "Debt has increased significantly. Consider reducing leverage."
    });
} else {
    recommendations.push({
        type: "success",
        text: "Debt level appears to be under control."
    });
}

if (Number(cashFlowGrowth) < 0) {
    recommendations.push({
        type: "warning",
        text: "Operating cash flow is weakening. Monitor liquidity closely."
    });
} else {
    recommendations.push({
        type: "success",
        text: "Cash flow remains healthy and supports future operations."
    });
}
// =========================================================
// EXECUTIVE REPORT
// =========================================================

const executiveReport = `

Company: ${riskData?.company}

Financial Year: ${riskData?.year}

Sector: ${riskData?.sector}

--------------------------------------------------

Overall Financial Health

The company has a ${riskData?.risk_level} financial risk level with a risk score of ${riskData?.risk_score}.

Revenue Growth:
${revenueGrowth}%.

Profit Growth:
${profitGrowth}%.

Operating Cash Flow Growth:
${cashFlowGrowth}%.

Debt Growth:
${debtGrowth}%.

--------------------------------------------------

Key Strengths

${riskData?.strengths?.map(item=>"• "+item).join("\n")}

--------------------------------------------------

Key Risk Factors

${riskData?.risk_factors?.map(item=>"• "+item).join("\n")}

--------------------------------------------------

AI Recommendation

${recommendations.map(r=>"• "+r.text).join("\n")}

`;

// =========================================================
// INDUSTRY BENCHMARKS
// =========================================================

const industryBenchmark = {
  return_on_assets: 0.05,
  interest_coverage: 3.0,
  debt_to_equity: 1.0,
  operating_margin: 0.10,
  operating_cashflow_to_assets: 0.08,
  roce: 15.0
};

const benchmarkData = [
  {
    metric: "Return on Assets",
    value: riskData?.financial_metrics?.return_on_assets,
    benchmark: industryBenchmark.return_on_assets,
    higherBetter: true
  },
  {
    metric: "Interest Coverage",
    value: riskData?.financial_metrics?.interest_coverage,
    benchmark: industryBenchmark.interest_coverage,
    higherBetter: true
  },
  {
    metric: "Debt to Equity",
    value: riskData?.financial_metrics?.debt_to_equity,
    benchmark: industryBenchmark.debt_to_equity,
    higherBetter: false
  },
  {
    metric: "Operating Margin",
    value: riskData?.financial_metrics?.operating_margin,
    benchmark: industryBenchmark.operating_margin,
    higherBetter: true
  },
  {
    metric: "Operating Cashflow / Assets",
    value: riskData?.financial_metrics?.operating_cashflow_to_assets,
    benchmark: industryBenchmark.operating_cashflow_to_assets,
    higherBetter: true
  },
  {
    metric: "ROCE %",
    value: riskData?.financial_metrics?.roce,
    benchmark: industryBenchmark.roce,
    higherBetter: true
  }
];

  // =========================================================
  // UI
  // =========================================================

  return (
    <div className="app">
      {/* =====================================================
          NAVBAR
      ===================================================== */}

      <nav className="navbar">
        <div className="brand">
          <div className="brand-icon">FI</div>

          <div>
            <div className="brand-name">
              Financial Intelligence AI
            </div>

            <div className="brand-subtitle">
              Company Risk Intelligence
            </div>
          </div>
        </div>

        <div
          className={
            backendStatus === "Connected"
              ? "status connected"
              : "status"
          }
        >
          <span className="status-dot"></span>
          {backendStatus}
        </div>
      </nav>

      <main className="main-content">
        {/* ===================================================
            HERO
        =================================================== */}

        <section className="hero">
          <div className="hero-badge">
            AI-Powered Financial Intelligence
          </div>

          <h1>
            Understand company risk
            <span> before it becomes obvious.</span>
          </h1>

          <p className="hero-description">
            Search thousands of companies and analyze
            financial health, historical risk and
            machine-learning insights.
          </p>

          {companyCount !== null && (
            <p className="company-count">
              Financial intelligence across{" "}
              <strong>
                {companyCount.toLocaleString()}+
              </strong>{" "}
              companies
            </p>
          )}

          {/* =================================================
              SEARCH
          ================================================= */}

          <div className="search-section">
            <div className="search-container">
              <div className="search-icon">
                <svg
                  width="21"
                  height="21"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                >
                  <circle cx="11" cy="11" r="8" />
                  <path d="m21 21-4.35-4.35" />
                </svg>
              </div>

              <input
                type="text"
                value={query}
                placeholder="Search for a company..."
                autoComplete="off"
                onChange={(event) => {
                  setQuery(event.target.value);
                  setSelectedCompany(null);
                  setRiskData(null);
                  setAnalysisError("");
                }}
              />

              {searching && (
                <div className="search-spinner"></div>
              )}

              {query && !searching && (
                <button
                  type="button"
                  className="clear-button"
                  onClick={clearSearch}
                >
                  ×
                </button>
              )}
            </div>

            {query.trim().length >= 2 &&
              !selectedCompany && (
                <div className="search-results">
                  {searching && (
                    <div className="search-message">
                      Searching companies...
                    </div>
                  )}

                  {!searching &&
                    !searchError &&
                    companies.length === 0 && (
                      <div className="search-message">
                        No companies found for "{query}".
                      </div>
                    )}

                  {!searching &&
                    companies.map((company) => (
                      <button
                        type="button"
                        className="company-result"
                        key={company}
                        onClick={() =>
                          selectCompany(company)
                        }
                      >
                        <div className="company-result-icon">
                          {company
                            .charAt(0)
                            .toUpperCase()}
                        </div>

                        <div className="company-result-info">
                          <span className="company-name">
                            {company}
                          </span>

                          <span className="company-action">
                            Analyze financial risk
                          </span>
                        </div>

                        <span className="result-arrow">
                          →
                        </span>
                      </button>
                    ))}

                  {searchError && (
                    <div className="search-error">
                      {searchError}
                    </div>
                  )}
                </div>
              )}
          </div>

          <p className="search-help">
            Try searching for{" "}
            <button
              type="button"
              onClick={() =>
                setQuery("Hindustan")
              }
            >
              Hindustan
            </button>
            ,{" "}
            <button
              type="button"
              onClick={() =>
                setQuery("Sharp")
              }
            >
              Sharp
            </button>
            {" "}or{" "}
            <button
              type="button"
              onClick={() =>
                setQuery("Microns")
              }
            >
              Microns
            </button>
          </p>

          {/* =================================================
              SELECTED COMPANY
          ================================================= */}

          {selectedCompany && (
            <div className="selected-company-card">
              <div className="selected-company-left">
                <div className="selected-icon">
                  {selectedCompany
                    .charAt(0)
                    .toUpperCase()}
                </div>

                <div>
                  <span className="selected-label">
                    SELECTED COMPANY
                  </span>

                  <h2>{selectedCompany}</h2>

                  <p>
                    Ready for financial risk analysis.
                  </p>
                </div>
              </div>

              <button
                type="button"
                className="analyze-button"
                onClick={analyzeCompany}
                disabled={analyzing}
              >
                {analyzing
                  ? "Analyzing..."
                  : "Analyze Company"}

                {!analyzing && <span>→</span>}
              </button>
            </div>
          )}

          {analysisError && (
            <div className="analysis-error">
              <strong>Analysis failed</strong>
              <span>{analysisError}</span>
            </div>
          )}
        </section>

        {/* ===================================================
            RISK DASHBOARD
        =================================================== */}

        {riskData && (
          <section
            className="risk-dashboard"
            ref={dashboardRef}
          >
            {/* DASHBOARD HEADER */}

            <div className="dashboard-header">
              <div>
                <span className="dashboard-label">
                  FINANCIAL RISK ANALYSIS
                </span>

                <h2>{riskData.company}</h2>

                <div className="company-meta">
                  <span>
                    Financial Year{" "}
                    <strong>{riskData.year}</strong>
                  </span>

                  <span className="meta-divider"></span>

                  <span>{riskData.sector}</span>
                </div>
              </div>

              <div
                className={`risk-level-badge ${getRiskClass(
                  riskData.risk_level
                )}`}
              >
              <button
    className="export-button"
    onClick={exportPDF}
>
    📄 Export PDF
<button
    className="excel-button"
    onClick={exportExcel}
>
    📊 Export Excel
</button>
</button>
                {riskData.risk_level} RISK
              </div>
            </div>

            {/* =================================================
                RISK SCORE
            ================================================= */}

            <div className="dashboard-top-grid">
              <div className="risk-score-card">
                <span className="card-label">
                  ML RISK SCORE
                </span>

                <div className="score-row">
                  <span className="risk-score-number">
                    {Number(
                      riskData.risk_score
                    ).toFixed(2)}
                  </span>

                  <span className="risk-score-total">
                    / 100
                  </span>
                </div>

                <div className="risk-progress">
                  <div
                    className={`risk-progress-fill ${getRiskClass(
                      riskData.risk_level
                    )}`}
                    style={{
                      width: `${Math.min(
                        Math.max(
                          Number(
                            riskData.risk_score
                          ),
                          0
                        ),
                        100
                      )}%`,
                    }}
                  ></div>
                </div>

                <div className="risk-scale">
                  <span>Lower Risk</span>
                  <span>Higher Risk</span>
                </div>

                <p className="risk-description">
                  {getRiskMessage(
                    riskData.risk_level
                  )}
                </p>
              </div>

              <div className="summary-card">
                <span className="card-label">
                  RISK CLASSIFICATION
                </span>

                <div
                  className={`summary-risk ${getRiskClass(
                    riskData.risk_level
                  )}`}
                >
                  {riskData.risk_level}
                </div>

                <p>
                  This score estimates the model's
                  predicted financial distress risk
                  based on available financial
                  indicators.
                </p>

                <div className="summary-footer">
                  <span>Model output</span>
                  <strong>
                    {Number(
                      riskData.risk_score
                    ).toFixed(1)}
                    %
                  </strong>
                </div>
              </div>
            </div>

            {/* =================================================
                METRICS
            ================================================= */}

            <div className="dashboard-section">
              <div className="section-heading">
                <div>
                  <span className="dashboard-label">
                    COMPANY FUNDAMENTALS
                  </span>

                  <h3>Financial Health Metrics</h3>
                </div>

                <span className="metric-count">
                  {Object.keys(
                    riskData.financial_metrics || {}
                  ).length}{" "}
                  metrics
                </span>
              </div>

              <div className="metrics-grid">
                {Object.entries(
                  riskData.financial_metrics || {}
                ).map(([name, value]) => (
                  <div
                    className="metric-card"
                    key={name}
                  >
                    <span className="metric-name">
                      {formatMetricName(name)}
                    </span>

                    <strong className="metric-value">
                      {formatMetricValue(
                        name,
                        value
                      )}
                    </strong>
                  </div>
                ))}
              </div>
            </div>

            {/* =================================================
                RISK FACTORS + STRENGTHS
            ================================================= */}

            <div className="insight-grid">
              <div className="insight-card risk-factors-card">
                <div className="insight-header">
                  <div className="insight-icon warning">
                    !
                  </div>

                  <div>
                    <span className="dashboard-label">
                      RISK SIGNALS
                    </span>

                    <h3>Key Risk Factors</h3>
                  </div>
                </div>

                <div className="insight-list">
                  {riskData.risk_factors &&
                  riskData.risk_factors.length >
                    0 ? (
                    riskData.risk_factors.map(
                      (factor, index) => (
                        <div
                          className="insight-item"
                          key={index}
                        >
                          <span className="insight-dot warning-dot"></span>

                          <p>{factor}</p>
                        </div>
                      )
                    )
                  ) : (
                    <div className="empty-insight">
                      No major rule-based financial
                      warning signals were identified.
                    </div>
                  )}
                </div>
              </div>

              <div className="insight-card strengths-card">
                <div className="insight-header">
                  <div className="insight-icon strength">
                    ✓
                  </div>

                  <div>
                    <span className="dashboard-label">
                      POSITIVE SIGNALS
                    </span>

                    <h3>Financial Strengths</h3>
                  </div>
                </div>

                <div className="insight-list">
                  {riskData.strengths &&
                  riskData.strengths.length >
                    0 ? (
                    riskData.strengths.map(
                      (strength, index) => (
                        <div
                          className="insight-item"
                          key={index}
                        >
                          <span className="insight-dot strength-dot"></span>

                          <p>{strength}</p>
                        </div>
                      )
                    )
                  ) : (
                    <div className="empty-insight">
                      No major financial strengths were
                      identified.
                    </div>
                  )}
                </div>
              </div>
            </div>
            {/* =========================================================
    HISTORICAL RISK
========================================================= */}

<div className="dashboard-section">

    <div className="section-heading">

        <div>

            <span className="dashboard-label">
                HISTORICAL ANALYSIS
            </span>

            <h3>Historical Risk Trend</h3>

        </div>

    </div>

    {historyLoading ? (

        <p>Loading historical analysis...</p>

    ) : historyError ? (

        <p>{historyError}</p>

    ) : history.length > 0 ? (

        <>

            <div className="metrics-grid">

                <div className="metric-card">
                    <span className="metric-name">Average Risk</span>
                    <strong className="metric-value">
                        {averageRisk}
                    </strong>
                </div>

                <div className="metric-card">
                    <span className="metric-name">Highest Risk</span>
                    <strong className="metric-value">
                        {highestRisk?.risk_score}
                    </strong>
                </div>

                <div className="metric-card">
                    <span className="metric-name">Highest Year</span>
                    <strong className="metric-value">
                        {highestRisk?.year}
                    </strong>
                </div>

                <div className="metric-card">
                    <span className="metric-name">Lowest Risk</span>
                    <strong className="metric-value">
                        {lowestRisk?.risk_score}
                    </strong>
                </div>

                <div className="metric-card">
                    <span className="metric-name">Latest Risk</span>
                    <strong className="metric-value">
                        {latestRisk?.risk_score}
                    </strong>
                </div>

            </div>

            <div
  className="history-chart"
  style={{
    width: "100%",
    height: 320,
    marginTop: 30,
  }}
>
{historyData?.trend && (
    <div className="trend-badge">
        {historyData.trend}
    </div>
)}

  <ResponsiveContainer width="100%" height="100%">
    <LineChart data={history}>
      <CartesianGrid strokeDasharray="3 3" />

      <XAxis dataKey="year" />

      <YAxis />

      <Tooltip />

      <Line
        type="monotone"
        dataKey="risk_score"
        stroke="#3b82f6"
        strokeWidth={3}
      />
    </LineChart>
  </ResponsiveContainer>
</div>

        </>

    ) : (

        <p>No historical data available.</p>

    )}

</div>
{/* =========================================================
    FINANCIAL TRENDS
========================================================= */}
{/* =========================================================
    FINANCIAL ANALYTICS
========================================================= */}

{financials.length > 0 && (

<div className="dashboard-section">

    <div className="section-heading">

        <div>

            <span className="dashboard-label">
                FINANCIAL ANALYTICS
            </span>

            <h3>Financial Performance Trends</h3>

        </div>

    </div>
    <div className="financial-summary-card">
  <h4>🤖 AI Financial Summary</h4>

  <ul>
    {financialSummary.map((item, index) => (
      <li key={index}>{item}</li>
    ))}
  </ul>
</div>
<div className="recommendation-card">
<div className="executive-report-card">

<h4>📄 Executive Financial Report</h4>

<pre>

{executiveReport}

</pre>

</div>

    <h4>💡 AI Recommendations</h4>

    <div className="recommendation-list">

        {recommendations.map((item, index) => (

            <div
                key={index}
                className={`recommendation-item ${item.type}`}
            >
            <>
    {item.type === "success" && "✅ "}
    {item.type === "warning" && "⚠️ "}
    {item.type === "danger" && "🚨 "}
    {item.text}
</>
            </div>

        ))}

    </div>

</div>
{/* =========================================================
    INDUSTRY BENCHMARK
========================================================= */}

<div className="benchmark-card">

    <h4>📊 Industry Benchmark Analysis</h4>

    <table className="benchmark-table">

        <thead>

            <tr>

                <th>Metric</th>

                <th>Company</th>

                <th>Benchmark</th>

                <th>Status</th>

            </tr>

        </thead>

        <tbody>

            {benchmarkData.map((item, index) => {

                if (
                    item.value === null ||
                    item.value === undefined
                ) {
                    return null;
                }

                const good =
                    item.higherBetter
                        ? item.value >= item.benchmark
                        : item.value <= item.benchmark;

                return (

                    <tr key={index}>

                        <td>{item.metric}</td>

                        <td>

{typeof item.value==="number"

? item.value.toFixed(2)

: item.value}

</td>

                <td>

{item.benchmark.toFixed(2)}

</td>

                        <td>

                            <span
                                className={
                                    good
                                        ? "benchmark-good"
                                        : "benchmark-bad"
                                }
                            >
                                {good
                                    ? "🟢 Above Benchmark"
                                    : "🔴 Below Benchmark"}
                            </span>

                        </td>

                    </tr>

                );

            })}

        </tbody>

    </table>

</div>
<div className="metrics-grid">

    <div className="metric-card">
        <span className="metric-name">
            Net Profit Margin
        </span>

        <strong className="metric-value">
            {netProfitMargin}%
        </strong>
    </div>

    <div className="metric-card">
        <span className="metric-name">
            Debt Ratio
        </span>

        <strong className="metric-value">
            {debtRatio}%
        </strong>
    </div>

    <div className="metric-card">
        <span className="metric-name">
            Cash Flow Margin
        </span>

        <strong className="metric-value">
            {cashFlowMargin}%
        </strong>
    </div>

</div>
    <div className="metrics-grid">

    <div className="metric-card">
        <span className="metric-name">Revenue</span>
        <strong className="metric-value">
    ₹{Number(financials[financials.length - 1]?.sales || 0).toFixed(2)} Cr
</strong>

<span
    style={{
        color: Number(revenueGrowth) >= 0 ? "#16a34a" : "#dc2626",
        fontWeight: 600,
        marginTop: "8px",
        display: "block"
    }}
>
    {Number(revenueGrowth) >= 0 ? "▲" : "▼"} {Math.abs(Number(revenueGrowth))}%
</span>
    </div>

    <div className="metric-card">
        <span className="metric-name">Net Profit</span>
       <strong className="metric-value">
    ₹{Number(
        financials[financials.length - 1]?.net_profit || 0
    ).toFixed(2)} Cr
</strong>

<span
    className={`growth-indicator ${
        Number(profitGrowth) >= 0
            ? "growth-positive"
            : "growth-negative"
    }`}
>
    {Number(profitGrowth) >= 0 ? "▲" : "▼"} {Math.abs(Number(profitGrowth))}%
</span>
    </div>

    <div className="metric-card">
        <span className="metric-name">
            Operating Cash Flow
        </span>
       <strong className="metric-value">
    ₹{Number(
        financials[financials.length - 1]?.operating_cash_flow || 0
    ).toFixed(2)} Cr
</strong>

<span
    className={`growth-indicator ${
        Number(cashFlowGrowth) >= 0
            ? "growth-positive"
            : "growth-negative"
    }`}
>
    {Number(cashFlowGrowth) >= 0 ? "▲" : "▼"} {Math.abs(Number(cashFlowGrowth))}%
</span>
    </div>

    <div className="metric-card">
        <span className="metric-name">Total Debt</span>
       <strong className="metric-value">
    ₹{Number(
        financials[financials.length - 1]?.total_debt || 0
    ).toFixed(2)} Cr
</strong>

<span
    className={`growth-indicator ${
    Number(debtGrowth) <= 0
        ? "growth-positive"
        : "growth-negative"
}`}
>
    {Number(debtGrowth) >= 0 ? "▲" : "▼"} {Math.abs(Number(debtGrowth))}%
</span>
    </div>

</div>

    <div className="financial-chart-grid">

        {/* Revenue */}

        <div className="chart-card">

            <h4>📈 Revenue Trend</h4>

            <ResponsiveContainer width="100%" height={300}>

                <LineChart data={financials}>

                    <CartesianGrid strokeDasharray="3 3"/>

                    <XAxis dataKey="year"/>

                    <YAxis
  tickFormatter={(value) => `₹${value}`}
/>

                    <Tooltip
  formatter={(value) => [`₹${Number(value).toFixed(2)} Cr`, "Value"]}
  labelFormatter={(label) => `Year: ${label}`}
/>

                   <Line
    type="monotone"
    dataKey="sales"
    stroke="#2563eb"
    strokeWidth={3}
    dot={false}
    activeDot={{ r: 6 }}
    animationDuration={1200}
/>

                </LineChart>

            </ResponsiveContainer>

        </div>

        {/* Profit */}

        <div className="chart-card">

            <h4>💰 Net Profit</h4>

            <ResponsiveContainer width="100%" height={300}>

                <LineChart data={financials}>

                    <CartesianGrid strokeDasharray="3 3"/>

                    <XAxis dataKey="year"/>

                    <YAxis
  tickFormatter={(value) => `₹${value}`}
/>

                    <Tooltip
  formatter={(value) => [`₹${Number(value).toFixed(2)} Cr`, "Value"]}
  labelFormatter={(label) => `Year: ${label}`}
/>

                   <Line
    type="monotone"
    dataKey="net_profit"
    stroke="#16a34a"
    strokeWidth={3}
    dot={false}
    activeDot={{ r: 6 }}
    animationDuration={1200}
/>

                </LineChart>

            </ResponsiveContainer>

        </div>

        {/* Cash Flow */}

        <div className="chart-card">

            <h4>💵 Operating Cash Flow</h4>

            <ResponsiveContainer width="100%" height={300}>

                <LineChart data={financials}>

                    <CartesianGrid strokeDasharray="3 3"/>

                    <XAxis dataKey="year"/>

                    <YAxis
  tickFormatter={(value) => `₹${value}`}
/>

                    <Tooltip
  formatter={(value) => [`₹${Number(value).toFixed(2)} Cr`, "Value"]}
  labelFormatter={(label) => `Year: ${label}`}
/>

                    <Line
                        type="monotone"
                        dataKey="operating_cash_flow"
                        stroke="#9333ea"
                        strokeWidth={3}
                        dot={false}
                        activeDot={{ r: 6 }}
                        animationDuration={1200}
                    />

                </LineChart>

            </ResponsiveContainer>

        </div>

        {/* Debt */}

        <div className="chart-card">

            <h4>🏦 Total Debt</h4>

            <ResponsiveContainer width="100%" height={300}>

                <LineChart data={financials}>

                    <CartesianGrid strokeDasharray="3 3"/>

                    <XAxis dataKey="year"/>

                    <YAxis
  tickFormatter={(value) => `₹${value}`}
/>

                    <Tooltip
  formatter={(value) => [`₹${Number(value).toFixed(2)} Cr`, "Value"]}
  labelFormatter={(label) => `Year: ${label}`}
/>

                   <Line
    type="monotone"
    dataKey="total_debt"
    stroke="#dc2626"
    strokeWidth={3}
    dot={false}
    activeDot={{ r: 6 }}
    animationDuration={1200}
/>

                </LineChart>

            </ResponsiveContainer>

        </div>

    </div>

</div>

)}

            {/* DISCLAIMER */}

            <div className="model-note">
              <strong>Model note:</strong>{" "}
              Financial Intelligence AI provides
              machine-learning based risk indicators
              using historical financial data. The
              output should not be interpreted as
              investment advice or a guarantee of
              future financial performance.
            </div>
          </section>
        )}

        {/* ===================================================
            FEATURES
        =================================================== */}

        {!riskData && (
          <section className="feature-grid">
            <div className="feature-card">
              <div className="feature-number">
                01
              </div>

              <h3>ML Risk Score</h3>

              <p>
                Predict potential financial distress
                using your trained machine-learning
                model.
              </p>
            </div>

            <div className="feature-card">
              <div className="feature-number">
                02
              </div>

              <h3>Risk History</h3>

              <p>
                Understand how a company's predicted
                financial risk has changed over time.
              </p>
            </div>

            <div className="feature-card">
              <div className="feature-number">
                03
              </div>

              <h3>Explainable AI</h3>

              <p>
                Discover which financial factors are
                increasing or reducing predicted risk.
              </p>
            </div>
          </section>
        )}
      </main>
    </div>
  );
}

export default App;