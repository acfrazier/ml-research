manifest {
    apiVersion = 2,
    name = "Draynor Willow Guard",
    version = "1.1",
    author = "ForestOps",
    description = "Chop willows at the Draynor site with food safety and death recovery.",
    category = "Gathering",
    tags = { "woodcutting", "willow", "site", "safety" },
    settings = {
        disposition = {
            type = "string",
            default = "Bank",
            options = { "Bank", "Power" },
            label = "Disposition",
        },
        bankName = {
            type = "string",
            default = "Draynor",
            optionsFrom = "named-banks",
            label = "Named bank",
            showIf = { key = "disposition", anyOf = { "Bank" } },
        },
        eatBelow = { type = "number", default = 35, min = 10, max = 90, label = "Eat below HP", group = "Safety" },
        maxDeaths = { type = "number", default = 2, min = 0, max = 10, label = "Max deaths", group = "Safety" },
    },
    capabilities = {},
}

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local disp = api.settings.str("disposition", "Bank")
        local cfg = {
            skill = "Woodcutting",
            woodcuttingResources = { "willow" },
            targetPreference = "Nearest",
            tickMethod = "Off",
            location = "Site",
            site = "woodcutting.draynor.willows",
            radius = 14,
            disposition = disp,
            bank = if disp == "Bank" then api.settings.str("bankName", "Draynor") else "Nearest",
            buyTools = true,
            food = "Lobster",
            foodTarget = 4,
            eatBelow = api.settings.num("eatBelow", 35),
            allowTeleports = true,
            allowWilderness = false,
            allowDangerZones = false,
            deathPolicy = "Recover",
            maxDeaths = api.settings.num("maxDeaths", 2),
        }
        local outcome = api.gather.run(cfg)
        if outcome.kind == "done" and outcome.value ~= nil then
            local ended = outcome.value
            if ended["end"] == "blocked" and ended.failure ~= nil then
                api.stop("Blocked (" .. ended.failure.code .. "): " .. ended.failure.message)
            end
            api.stop("Willow session ended: " .. ended["end"])
        end
        api.stop("Gatherer outcome: " .. outcome.kind)
    end,
}
