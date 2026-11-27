// Constants tailored for Bengaluru / Indian residential solar context
const SOLAR_IRRADIANCE_KW_M2 = 1.0; // Standard Test Condition: 1 kW/m²
const PERFORMANCE_RATIO = 0.85;     // Accounts for inverter, wiring & temperature losses
const TARIFF_INR_PER_KWH = 7.0;     // Avg residential slab tariff (₹/unit)
const CO2_KG_PER_KWH = 0.82;        // Indian grid emission factor (CEA baseline)

let weatherFactor = 1.0;

// DOM Elements
const areaInput = document.getElementById("panelArea");
const effInput = document.getElementById("efficiency");
const sunInput = document.getElementById("sunHours");
const consInput = document.getElementById("consumption");

// Chart Instances
let comparisonChart;
let seasonalChart;

function initCharts() {
  const ctx1 = document.getElementById("comparisonChart").getContext("2d");
  comparisonChart = new Chart(ctx1, {
    type: "bar",
    data: {
      labels: ["Household Demand", "Solar Generated"],
      datasets: [{
        label: "kWh / Month",
        data: [450, 530],
        backgroundColor: ["#64748b", "#0f62fe"],
        borderRadius: 8
      }]
    },
    options: {
      responsive: true,
      plugins: { legend: { display: false } },
      scales: { y: { beginAtZero: true } }
    }
  });

  const ctx2 = document.getElementById("seasonalChart").getContext("2d");
  seasonalChart = new Chart(ctx2, {
    type: "line",
    data: {
      labels: ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
      datasets: [{
        label: "Est. Monthly Solar (kWh)",
        data: [],
        borderColor: "#f59e0b",
        backgroundColor: "rgba(245, 158, 11, 0.15)",
        fill: true,
        tension: 0.35
      }]
    },
    options: {
      responsive: true,
      plugins: { legend: { display: false } },
      scales: { y: { beginAtZero: true } }
    }
  });
}

function updateCalculator() {
  const area = parseFloat(areaInput.value);
  const efficiency = parseFloat(effInput.value) / 100;
  const sunHours = parseFloat(sunInput.value);
  const monthlyDemand = parseFloat(consInput.value);

  // Update input value labels
  document.getElementById("areaVal").textContent = area;
  document.getElementById("effVal").textContent = (efficiency * 100).toFixed(1).replace(".0", "");
  document.getElementById("sunVal").textContent = sunHours.toFixed(1);
  document.getElementById("consVal").textContent = monthlyDemand;

  // Helper hints
  const systemKw = area * efficiency * SOLAR_IRRADIANCE_KW_M2;
  const approxPanels = Math.round((systemKw * 1000) / 400);
  document.getElementById("areaHint").textContent =
    `≈ ${approxPanels} panels (400W each) • ${systemKw.toFixed(1)} kW system`;

  const estMonthlyBill = monthlyDemand * TARIFF_INR_PER_KWH;
  document.getElementById("billHint").textContent =
    `Estimated monthly bill: ₹${Math.round(estMonthlyBill).toLocaleString("en-IN")} (@ ₹${TARIFF_INR_PER_KWH}/unit)`;

  // Core Solar Yield Formula: Area * Efficiency * Peak Sun Hours * Performance Ratio * Weather Factor
  const dailyKwh = area * efficiency * sunHours * PERFORMANCE_RATIO * weatherFactor;
  const monthlyKwh = dailyKwh * 30;
  const yearlyKwh = dailyKwh * 365;

  // Coverage & Savings
  const rawCoverage = (monthlyKwh / monthlyDemand) * 100;
  const cappedBar = Math.min(rawCoverage, 100);
  const coveredUnits = Math.min(monthlyKwh, monthlyDemand);
  const monthlySavings = coveredUnits * TARIFF_INR_PER_KWH;
  const yearlySavings = monthlySavings * 12;

  // CO2 Avoided
  const co2Yearly = yearlyKwh * CO2_KG_PER_KWH;
  const treesEquivalent = Math.round(co2Yearly / 22);

  // Update Metric Cards
  document.getElementById("dailyKwh").textContent = `${dailyKwh.toFixed(2)} kWh`;
  document.getElementById("yearlyKwh").textContent = `${Math.round(yearlyKwh).toLocaleString("en-IN")} kWh`;
  document.getElementById("yearlySavings").textContent = `₹${Math.round(yearlySavings).toLocaleString("en-IN")}`;
  document.getElementById("monthlySavingsSub").textContent = `₹${Math.round(monthlySavings).toLocaleString("en-IN")} saved / month`;
  document.getElementById("co2Avoided").textContent = `${Math.round(co2Yearly).toLocaleString("en-IN")} kg`;
  document.getElementById("treesSub").textContent = `≈ ${treesEquivalent} trees planted`;

  // Update Coverage Banner
  document.getElementById("coveragePercent").textContent = `${Math.round(rawCoverage)}%`;
  document.getElementById("coverageBar").style.width = `${cappedBar}%`;

  const headline = document.getElementById("coverageHeadline");
  const subtext = document.getElementById("verdictSubtext");

  if (rawCoverage >= 100) {
    headline.textContent = "100%+ of Your Electricity Bill Covered!";
    subtext.textContent = `Produces ${Math.round(monthlyKwh - monthlyDemand)} extra kWh/month that can be exported via net metering.`;
  } else if (rawCoverage >= 70) {
    headline.textContent = `Covers ${Math.round(rawCoverage)}% of Your Monthly Bill`;
    subtext.textContent = "Strong fit! Covers almost all daytime and household electricity usage.";
  } else {
    headline.textContent = `Covers ${Math.round(rawCoverage)}% of Your Monthly Bill`;
    subtext.textContent = "Consider increasing panel area if you have extra unshaded roof space.";
  }

  // Update Comparison Chart
  comparisonChart.data.datasets[0].data = [monthlyDemand, Math.round(monthlyKwh)];
  comparisonChart.update();

  // Update Seasonal Chart (Bengaluru solar radiation profile multipliers)
  const seasonalMultipliers = [1.05, 1.12, 1.18, 1.14, 1.05, 0.85, 0.78, 0.82, 0.90, 0.96, 1.00, 1.02];
  seasonalChart.data.datasets[0].data = seasonalMultipliers.map(m => Math.round(monthlyKwh * m));
  seasonalChart.update();
}

// Event Listeners for Sliders
[areaInput, effInput, sunInput, consInput].forEach(el => {
  el.addEventListener("input", updateCalculator);
});

// Efficiency Preset Chips
document.querySelectorAll(".chip").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".chip").forEach(c => c.classList.remove("active"));
    btn.classList.add("active");
    effInput.value = btn.dataset.eff;
    updateCalculator();
  });
});

// Weather Condition Buttons
document.querySelectorAll(".weather-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".weather-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    weatherFactor = parseFloat(btn.dataset.factor);
    updateCalculator();
  });
});

// Copy Summary Button
document.getElementById("copySummaryBtn").addEventListener("click", () => {
  const summary = [
    "☀️ Solar Yield Estimate (RVCE DTL Calculator)",
    `• Roof Panel Area: ${areaInput.value} m² (${effInput.value}% efficiency)`,
    `• Daily / Yearly Generation: ${document.getElementById("dailyKwh").textContent} / ${document.getElementById("yearlyKwh").textContent}`,
    `• Bill Coverage: ${document.getElementById("coveragePercent").textContent}`,
    `• Estimated Savings: ${document.getElementById("yearlySavings").textContent}/year`,
    `• CO₂ Avoided: ${document.getElementById("co2Avoided").textContent}/year`
  ].join("\n");

  navigator.clipboard.writeText(summary).then(() => {
    const btn = document.getElementById("copySummaryBtn");
    btn.textContent = "Copied! ✓";
    setTimeout(() => (btn.textContent = "Copy Summary to Share"), 2000);
  });
});

// Initialize on Load
initCharts();
updateCalculator();