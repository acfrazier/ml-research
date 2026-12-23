manifest {
    apiVersion = 2,
    name = "Shop Arbitrage and Bank Stash Planner",
    version = "1.0.0",
    author = "merchant-l2",
    description = "Buys shop stock while preserving a coin reserve and banks batches automatically.",
    category = "Strategist",
    tags = { "l2", "shop", "banking", "arbitrage" },
    settings = {
        keeper = { type = "string", default = "Shop keeper", label = "Shop keeper" },
        item = { type = "string", default = "Vial of water", label = "Item to buy" },
        coinReserve = { type = "number", default = 5000, min = 0, max = 1000000, label = "Coin reserve" },
    },
    capabilities = {},
}

local phase = "AUDIT_FUNDS"
local coinsHeld = 0
local totalBought = 0
local bankTrips = 0

return {
    tick = function(api: Api)
        coinsHeld = api.inventory.count("Coins")
        local reserve = api.settings.num("coinReserve", 5000)
        if coinsHeld <= reserve then
            api.stop("Coins at or below reserve: " .. tostring(coinsHeld))
        end

        local item = api.settings.str("item", "Vial of water")
        phase = "WALK_SHOP"
        local w = api.walk.near(3223, 3216, 0, 2)
        if not w.ok then api.stop("Shop walk failed") end

        phase = "BUY_BATCH"
        local qty = math.max(1, math.min(10, api.inventory.free()))
        local res = api.shop.buy({
            keeper = api.settings.str("keeper", "Shop keeper"),
            item = item,
            quantity = qty,
        })
        totalBought += res.bought

        phase = "CHECK_FALLBACK"
        local fb = api.can_acquire(item, 5, { method = "shop" })
        api.log("Shop batch bought:", res.bought, "fallbackOk:", fb.ok)

        phase = "BANK_STOCK"
        local opened = api.bank.openNearest()
        if opened.status == "done" then
            api.bank.depositAll()
            api.bank.close()
            bankTrips += 1
        end
        phase = "DONE"
        api.stop("Arbitrage cycle banked " .. tostring(totalBought) .. " units")
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(18, 26, 20, 0.9)"
        ctx:fillRect(10, 10, 264, 74)
        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#4ade80"
        ctx:fillText("Shop Arbitrage [" .. phase .. "]", 18, 28)
        ctx.font = "11px monospace"
        ctx.fillStyle = "#f1f5f9"
        ctx:fillText(string.format("Coins:%d | Bought:%d | Trips:%d", coinsHeld, totalBought, bankTrips), 18, 52)
    end,
    onStop = function(reason: string)
        api.log("Arbitrage stopped:", reason, "bought=" .. tostring(totalBought), "trips=" .. tostring(bankTrips))
    end,
}
