manifest {
    apiVersion = 2,
    name = "Feather Shop Top-Up",
    version = "1.0",
    author = "FletchSupply",
    description = "Buy feathers directly from a nearby keeper and top up via shop acquisition.",
    category = "Economy",
    tags = { "shop", "acquire", "feathers" },
    settings = {
        directBatch = { type = "number", default = 10, min = 1, max = 500, label = "Direct keeper batch" },
        totalGoal = { type = "number", default = 50, min = 5, max = 5000, label = "Total feather goal" },
    },
    capabilities = {},
}

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local goal = api.settings.num("totalGoal", 50)
        local dry = api.can_acquire("Feather", goal, {
            method = "shop",
            allow_bank_fetch = true,
            allow_teleports = true,
        })
        api.log("Shop dry-run ok:", dry.ok, "est coins:", dry.coins)
        local direct = api.shop.buy({
            keeper = "Shop keeper",
            item = "Feather",
            quantity = api.settings.num("directBatch", 10),
        })
        if direct.refusal == "coins" then
            api.stop("Need more coins before buying feathers")
        elseif direct.refusal == "space" then
            api.stop("Clear backpack space for feathers")
        elseif direct.refusal == "stock" then
            api.log("Local keeper low on stock; switching to acquire")
        end
        local remaining = goal - direct.held
        if remaining > 0 then
            local fill = api.acquire("Feather", remaining, {
                method = "shop",
                allow_teleports = true,
                allow_bank_fetch = true,
            })
            api.log("Shop acquire finished:", fill.status, "held:", fill.held, "bought:", fill.bought)
        end
        api.stop("Feather procurement finished")
    end,
}
