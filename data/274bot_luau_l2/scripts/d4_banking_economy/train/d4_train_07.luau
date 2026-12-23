manifest {
    apiVersion = 2,
    name = "Counted Boss Kit Loader",
    version = "1.1",
    author = "PrepGuild",
    description = "Withdraw exact counts of Prayer potions and Sharks using bank.withdrawX.",
    category = "Banking",
    tags = { "banking", "withdrawX", "kit" },
    settings = {
        potions = { type = "number", default = 4, min = 1, max = 12, label = "Prayer potion(4) count" },
        sharks = { type = "number", default = 14, min = 1, max = 24, label = "Shark count" },
    },
    capabilities = {},
}

local banner = "Waiting"

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local opened = api.bank.openNearest()
        if opened.status ~= "done" then
            api.stop("Bank open failed: " .. opened.status)
        end
        local gen = api.bank.generation()
        local potStock = api.bank.count(2434) or 0
        local sharkStock = api.bank.count(385) or 0
        local wantPots = api.settings.num("potions", 4)
        local wantSharks = api.settings.num("sharks", 14)
        if potStock < wantPots or sharkStock < wantSharks then
            api.bank.close()
            api.stop("Insufficient kit supplies in bank")
        end
        api.bank.withdrawX({
            name = "Prayer potion(4)",
            count = wantPots,
            bank_item_id = 2434,
            lands_as_id = 2434,
            action = "Withdraw-X",
            bank_generation = gen,
        })
        api.wait()
        api.bank.withdrawX({
            name = "Shark",
            count = wantSharks,
            bank_item_id = 385,
            lands_as_id = 385,
            action = "Withdraw-X",
            bank_generation = gen,
        })
        api.wait()
        api.bank.close()
        banner = string.format("Loaded %d pots + %d sharks (gen %d)", wantPots, wantSharks, gen)
        api.stop(banner)
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(20, 18, 32, 0.82)"
        ctx:fillRect(8, 8, 250, 42)
        ctx.fillStyle = "#c8b4ff"
        ctx.font = "12px sans-serif"
        ctx:fillText(banner, 16, 33)
    end,
}
