# KPI Definitions

## Average Order Value (AOV)
Formula:
AOV = SUM(UnitPrice * Quantity * (1 - Discount)) / COUNT(DISTINCT OrderID)

## Gross Margin
Formula:
GM = SUM((UnitPrice - CostOfGoods) * Quantity * (1 - Discount))

CostOfGoods approximation:
If product-level cost is missing, use: CostOfGoods = 0.7 * UnitPrice
