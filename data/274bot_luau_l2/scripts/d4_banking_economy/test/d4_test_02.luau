manifest {
    apiVersion = 2,
    name = "Universal Acquire Dispatch",
    version = "1.0",
    author = "LogisticsLab",
    description = "Dry-run and execute item acquisition under any of the six acquire methods.",
    category = "Economy",
    tags = { "acquire", "planner", "settings" },
    settings = {
        item = { type = "string", default = "Tinderbox", label = "Item to acquire" },
        qty = { type = "number", default = 1, min = 1, max = 100, label = "Quantity" },
        method = {
            type = "string",
            default = "auto",
            options = { "auto", "bank", "shop", "ground", "gather", "craft" },
            optionLabels = {
                auto = "Automatic DAG",
                bank = "Bank only",
                shop = "Shop only",
                ground = "Ground spawn",
                gather = "Gather directly",
                craft = "Craft from recipe",
            },
            label = "Acquire method",
        },
        allowWilderness = {
            type = "boolean",
            default = false,
            label = "Allow wilderness",
            showIf = { key = "method", anyOf = { "auto", "ground", "gather" } },
        },
        allowTeleports = { type = "boolean", default = true, label = "Allow teleports" },
    },
    capabilities = {},
}

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local item = api.settings.str("item", "Tinderbox")
        local qty = api.settings.num("qty", 1)
        local opts = {
            method = api.settings.str("method", "auto"),
            allow_wilderness = api.settings.bool("allowWilderness", false),
            allow_teleports = api.settings.bool("allowTeleports", true),
        }
        local plan = api.can_acquire(item, qty, opts)
        if not plan.ok then
            api.stop("Refused (" .. plan.status .. "): " .. (plan.reason or "no route"))
        end
        local receipt = api.acquire(item, qty, opts)
        api.log("Universal acquire:", item, "status:", receipt.status, "held:", receipt.held, "steps:", receipt.steps)
        api.stop("Acquired " .. tostring(receipt.held) .. "x " .. item)
    end,
}
