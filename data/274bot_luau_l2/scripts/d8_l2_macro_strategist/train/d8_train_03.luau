manifest {
    apiVersion = 2,
    name = "Fishing and Food Stockpile Strategist",
    version = "1.0.0",
    author = "l2-supply",
    description = "Audits banked food reserves, stocks bait from shop, and trains Fishing to target.",
    category = "Strategist",
    tags = { "l2", "fishing", "shop", "stockpile" },
    settings = {
        targetFishing = { type = "number", default = 70, min = 1, max = 99, label = "Target Fishing" },
        lobsterQuota = { type = "number", default = 800, min = 50, max = 5000, label = "Bank Lobster quota" },
        keeper = { type = "string", default = "Shop keeper", label = "Bait shop keeper" },
    },
    capabilities = {},
}

local phase = "AUDIT"
local fishLvl = 0
local bankLobsters = 0
local boughtBait = 0
local fishYielded = 0

return {
    tick = function(api: Api)
        local st = api.stat("Fishing")
        fishLvl = if st ~= nil then st.base else 0
        bankLobsters = api.bank.count("Lobster") or 0

        if fishLvl >= api.settings.num("targetFishing", 70) and bankLobsters >= api.settings.num("lobsterQuota", 800) then
            phase = "COMPLETE"
            api.stop("Fishing & food stockpile satisfied")
        end

        phase = "PLAN_BAIT"
        local check = api.can_acquire("Feather", 100, { method = "shop" })
        api.log("Feather feasibility:", check.ok, check.status)

        phase = "BUY_BAIT"
        local receipt = api.shop.buy({
            keeper = api.settings.str("keeper", "Shop keeper"),
            item = "Feather",
            quantity = 100,
        })
        boughtBait += receipt.bought
        if receipt.refusal ~= nil then
            api.log("Shop partial/refusal:", receipt.refusal)
        end

        phase = "FISH"
        local out = api.gather.run({
            skill = "Fishing",
            fishingMethod = "Fly",
            baitTarget = 100,
            disposition = "Bank",
            bank = "Nearest",
            buyTools = true,
        })
        if out.kind == "done" and out.value ~= nil and out.value.counts ~= nil then
            fishYielded += out.value.counts.yielded
        end
        phase = "DONE"
        api.stop("Fishing cycle done: yielded=" .. tostring(fishYielded))
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(12, 24, 38, 0.9)"
        ctx:fillRect(10, 10, 260, 74)
        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#38bdf8"
        ctx:fillText("Fishing Stockpile [" .. phase .. "]", 18, 28)
        ctx.font = "11px monospace"
        ctx.fillStyle = "#f1f5f9"
        ctx:fillText(string.format("Fish L%d | Bank Lobsters: %d", fishLvl, bankLobsters), 18, 48)
        ctx:fillText(string.format("Bait bought: %d | Yielded: %d", boughtBait, fishYielded), 18, 66)
    end,
    onStop = function(reason: string)
        api.log("Fishing Strategist stopped:", reason, "yielded=" .. tostring(fishYielded))
    end,
}
