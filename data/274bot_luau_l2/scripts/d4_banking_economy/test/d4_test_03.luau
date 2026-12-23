manifest {
    apiVersion = 2,
    name = "Apothecary Vial Runner",
    version = "1.0",
    author = "HerbSupply",
    description = "Buy vials from a keeper, bank them, and report exact refusal diagnostics.",
    category = "Economy",
    tags = { "shop", "vials", "banking" },
    settings = {
        quantity = { type = "number", default = 14, min = 1, max = 27, label = "Vials per trip" },
    },
    capabilities = {},
}

local boughtTotal = 0
local lastRefusal = "none"

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local res = api.shop.buy({
            keeper = "Shop keeper",
            item = "Vial of water",
            quantity = api.settings.num("quantity", 14),
        })
        boughtTotal += res.bought
        lastRefusal = res.refusal or "none"
        if res.refusal == "coins" then
            api.stop("Insufficient coins for Vial of water")
        elseif res.refusal == "stock" then
            api.stop("Keeper out of Vial of water stock")
        elseif res.refusal == "space" then
            api.log("Backpack full; banking vials now")
        end
        api.walk.nearestBank()
        api.wait()
        local opened = api.bank.openNearest()
        if opened.status == "done" then
            api.bank.deposit("Vial of water")
            api.wait()
            api.bank.close()
        end
        api.stop(string.format("Vial run complete: bought=%d refusal=%s", boughtTotal, lastRefusal))
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(14, 22, 34, 0.8)"
        ctx:fillRect(8, 8, 232, 46)
        ctx.fillStyle = "#77ccff"
        ctx.font = "12px sans-serif"
        ctx:fillText("Vials bought: " .. tostring(boughtTotal), 16, 26)
        ctx.fillStyle = "#e0e8f0"
        ctx:fillText("Last refusal: " .. lastRefusal, 16, 44)
    end,
}
